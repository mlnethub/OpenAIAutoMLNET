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

// Placeholder used when a review has no usable text, the embeddings service rejects empty input
const string EmptyTextPlaceholder = "[no text]";

// Default number of inputs sent per embeddings request
const int DefaultEmbeddingBatchSize = 64;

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

// Number of inputs sent per embeddings request. Increase for higher throughput,
// lower it if you hit request size or rate limits.
var batchSize = int.TryParse(Environment.GetEnvironmentVariable("EMBEDDING_BATCH_SIZE"), out var configuredBatchSize) && configuredBatchSize > 0
    ? configuredBatchSize
    : DefaultEmbeddingBatchSize;

// Prepare data
var textPrepPipeline =
    ctx.Transforms.CopyColumns("Label","Score") // Create column called label
    .Append(ctx.Transforms.DropColumns("Score")) // Drop original Score column
    .Append(ctx.Transforms.Expression(
        outputColumnName: "PreembedText",
        expression: "(summary,text) => left(concat(summary,text), 4096)",
        inputColumnNames: new []{"Summary", "Text"})); // Concatenate summary and text columns and take first 4096 elements

// Apply text preprocessing so we know exactly which text gets embedded
var textPreppedData =
    textPrepPipeline.Fit(dataSubset).Transform(dataSubset);

// Get OpenAI embeddings in batches, one API call per batch instead of one per review
var embeddings = await GetEmbeddingsAsync(embeddingClient, textPreppedData.GetColumn<string>("PreembedText"), batchSize);

// Custom transform to attach the pre-computed embeddings to the data
var getEmbedding = (EmbeddingInput input, EmbeddingOutput output) =>
{
    output.Embeddings = embeddings[NormalizeText(input.PreembedText)];
};

// Apply embedding transform
var preprocessedData =
    ctx.Transforms.CustomMapping(getEmbedding, "GetEmbedding").Fit(textPreppedData).Transform(textPreppedData);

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

// Normalizes review text before it is sent to the embeddings service
static string NormalizeText(string? text) =>
    string.IsNullOrWhiteSpace(text) ? EmptyTextPlaceholder : text;

// Requests embeddings for a set of texts using batched API calls
static async Task<Dictionary<string, float[]>> GetEmbeddingsAsync(
    EmbeddingClient client,
    IEnumerable<string> texts,
    int batchSize)
{
    // Deduplicate so identical review texts are only embedded once
    var uniqueTexts = new List<string>();
    var seen = new HashSet<string>(StringComparer.Ordinal);
    foreach (var text in texts)
    {
        var key = NormalizeText(text);
        if (seen.Add(key))
        {
            uniqueTexts.Add(key);
        }
    }

    var embeddings = new Dictionary<string, float[]>(StringComparer.Ordinal);
    var batchCount = (uniqueTexts.Count + batchSize - 1) / batchSize;

    for (var offset = 0; offset < uniqueTexts.Count; offset += batchSize)
    {
        var batch = uniqueTexts.GetRange(offset, Math.Min(batchSize, uniqueTexts.Count - offset));
        Console.WriteLine($"Embedding batch {offset / batchSize + 1}/{batchCount} ({batch.Count} inputs)...");

        var result = await client.GenerateEmbeddingsAsync(batch);

        // Convert to float[]
        var index = 0;
        foreach (var embedding in result.Value)
        {
            embeddings[batch[index]] = embedding.ToFloats().ToArray();
            index++;
        }

        if (index != batch.Count)
        {
            throw new InvalidOperationException($"The embeddings service returned {index} vectors for a batch of {batch.Count} inputs.");
        }
    }

    return embeddings;
}

public class EmbeddingInput
{
    public string PreembedText { get; set; } = string.Empty;

}

public class EmbeddingOutput
{
    [VectorType(1536)]
    public float[] Embeddings { get; set; } = [];
}