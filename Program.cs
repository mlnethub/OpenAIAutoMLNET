// Add using statements
using Azure.AI.OpenAI;
using Microsoft.ML;
using Microsoft.ML.AutoML;
using Microsoft.ML.Data;
using OpenAI.Embeddings;
using System.ClientModel;

// Initialize Azure OpenAI client
var endpoint = new Uri(Environment.GetEnvironmentVariable("OPENAI_ENDPOINT") ??
    throw new ArgumentException("OPENAI_ENDPOINT environment variable must be set"));
var key = new ApiKeyCredential(Environment.GetEnvironmentVariable("OPENAI_KEY")
    ?? throw new ArgumentException("OPENAI_KEY environment variable must be set"));
var deploymentName = Environment.GetEnvironmentVariable("OPENAI_DEPLOYMENT") ??
    throw new ArgumentException("OPENAI_DEPLOYMENT environment variable must be set");

AzureOpenAIClient azureClient = new(endpoint, key);

// Initialize MLContext
var ctx = new MLContext();

// Get column information
// Dataset https://www.kaggle.com/datasets/snap/amazon-fine-food-reviews?resource=download
var inferResults = ctx.Auto().InferColumns("data/Reviews.csv", hasHeader: true, labelColumnIndex:6, separatorChar:',', groupColumns:false);

// Load data
var textLoader = ctx.Data.CreateTextLoader(inferResults.TextLoaderOptions);
var data = textLoader.Load("data/Reviews.csv");

// Drop columns
var dropOperation = ctx.Transforms.DropColumns([ "Id", "ProductId", "UserId","ProfileName", "HelpfulnessNumerator", "HelpfulnessDenominator"]);
var droppedColsDv = dropOperation.Fit(data).Transform(data);

// Get most recent reviews (lower bound is unix timestamp for Jan 1, 2012)
var mostRecentDv = ctx.Data.FilterRowsByColumn(droppedColsDv, "Time", lowerBound: 1325394000.0);

// Shuffle data
var shuffledData = ctx.Data.ShuffleRows(mostRecentDv);

// Create a subset of 500 rows
var dataSubset = ctx.Data.TakeRows(shuffledData, 500);

EmbeddingClient embeddingClient = azureClient.GetEmbeddingClient(deploymentName);

// Custom transform to get OpenAI embeddings
var getEmbedding = (EmbeddingInput input, EmbeddingOutput output) =>
{
    OpenAIEmbedding embedding = embeddingClient.GenerateEmbedding(input.PreembedText);

    // Convert to float[]
    output.Embeddings = embedding.ToFloats().ToArray();
};

// Prepare data
var dataPrepPipeline = 
    ctx.Transforms.CopyColumns("Label","Score") // Create column called label
    .Append(ctx.Transforms.DropColumns("Score")) // Drop original Score column
    .Append(ctx.Transforms.Expression(
        outputColumnName: "PreembedText",
        expression: "(summary,text) => left(concat(summary,text), 4096)",
        inputColumnNames: new []{"Summary", "Text"})) // Concatenate summary and text columns and take first 4096 elements
    .Append(ctx.Transforms.CustomMapping(getEmbedding, "GetEmbedding")); // Get OpenAI embeddings

// Apply preprocessing transforms
var preprocessedData = 
    dataPrepPipeline.Fit(dataSubset).Transform(dataSubset);

// Split data into train (400 reviews) / test (100 reviews) sets
var trainTestData = ctx.Data.TrainTestSplit(preprocessedData, testFraction: 0.2);

// Define AutoML Task
var regressionPipeline = ctx.Auto().Regression(labelColumnName: "Label", featureColumnName: "Embeddings", useLgbm: false);

// Initialize Experiment
var experiment = ctx.Auto().CreateExperiment();

// Configure experiment
// This may take longer than 180 seconds
experiment
    .SetDataset(trainTestData.TrainSet)
    .SetPipeline(regressionPipeline)
    .SetRegressionMetric(RegressionMetric.MeanAbsoluteError)
    .SetTrainingTimeInSeconds(180);

// Configure monitor
var monitor = new ExperimentMonitor(regressionPipeline);
experiment.SetMonitor<ExperimentMonitor>(monitor);

// Run experiment
var experimentResult = await experiment.RunAsync();

// Get model
var model = experimentResult.Model;

// Use model to make predictions on test dataset
var predictions = model.Transform(trainTestData.TestSet);

// Calculate evaluation metrics on test dataset
var testEvaluationMetrics = ctx.Regression.Evaluate(predictions); 

// Output Mean Absoute Error
Console.WriteLine($"Test Set MAE: {testEvaluationMetrics.MeanAbsoluteError}");

public class EmbeddingInput
{
    public string PreembedText { get; set; } = string.Empty;

}

public class EmbeddingOutput
{
    public string PreembedText { get; set; } = string.Empty;

    [VectorType(1536)]
    public float[] Embeddings { get; set; } = [];
}