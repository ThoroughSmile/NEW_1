using System.Diagnostics;
using System.Globalization;
using System.IO.Compression;
using System.Reflection;
using System.Text;
using System.Windows.Forms;

namespace IKBenchmark;

internal static class Program
{
    [STAThread]
    private static void Main()
    {
        ApplicationConfiguration.Initialize();
        Application.Run(new BenchmarkForm());
    }
}

internal sealed class BenchmarkForm : Form
{
    private const int Threads = 4;
    private const int Repetitions = 5;
    private readonly string runtimeRoot;
    private readonly TextBox modelPathBox;
    private readonly Button runButton;
    private readonly Button openResultsButton;
    private readonly Label statusLabel;
    private readonly RichTextBox logBox;
    private string? selectedModel;
    private string? lastResultsDirectory;
    private bool running;

    public BenchmarkForm()
    {
        Text = "NEW_1 — IK vs llama.cpp CPU Benchmark";
        ClientSize = new Size(900, 660);
        MinimumSize = new Size(800, 590);
        StartPosition = FormStartPosition.CenterScreen;
        Font = new Font("Segoe UI", 9F);

        var header = new Label {
            Left = 24, Top = 18, Width = 850, Height = 32,
            Text = "IK llama vs upstream llama.cpp — matched CPU test",
            Font = new Font("Segoe UI", 16F, FontStyle.Bold)
        };
        var instructions = new Label {
            Left = 24, Top = 56, Width = 850, Height = 42,
            Text = "Select your Qwen3.5 0.8B Q4_K_M GGUF. Both engines run on this PC with the same model, 4 threads, AVX2/FMA, and AVX-512 disabled."
        };
        var modelLabel = new Label { Left = 24, Top = 112, Width = 95, Height = 25, Text = "Model file:" };
        modelPathBox = new TextBox {
            Left = 112, Top = 108, Width = 650, Height = 28,
            ReadOnly = true, Anchor = AnchorStyles.Top | AnchorStyles.Left | AnchorStyles.Right
        };
        var browseButton = new Button {
            Left = 770, Top = 106, Width = 105, Height = 30,
            Text = "Choose GGUF…", Anchor = AnchorStyles.Top | AnchorStyles.Right
        };
        browseButton.Click += (_, _) => ChooseModel();

        runButton = new Button {
            Left = 24, Top = 146, Width = 205, Height = 36,
            Text = "Run matched benchmark", Enabled = false
        };
        runButton.Click += async (_, _) => await RunBenchmarkAsync();

        openResultsButton = new Button {
            Left = 240, Top = 146, Width = 145, Height = 36,
            Text = "Open results folder", Enabled = false
        };
        openResultsButton.Click += (_, _) => OpenResults();

        statusLabel = new Label {
            Left = 402, Top = 151, Width = 470, Height = 28,
            Text = "Ready — select the GGUF file."
        };
        logBox = new RichTextBox {
            Left = 24, Top = 194, Width = 851, Height = 440,
            ReadOnly = true, WordWrap = false, DetectUrls = false,
            Font = new Font("Consolas", 9F),
            Anchor = AnchorStyles.Top | AnchorStyles.Bottom | AnchorStyles.Left | AnchorStyles.Right
        };

        Controls.AddRange(new Control[] {
            header, instructions, modelLabel, modelPathBox, browseButton,
            runButton, openResultsButton, statusLabel, logBox
        });

        try {
            runtimeRoot = ExtractRunners();
            AppendLog("Benchmark runners loaded.");
            AppendLog("No Git, CMake, Python, source code, or build tools are needed on this PC.");
        }
        catch (Exception ex) {
            runtimeRoot = "";
            statusLabel.Text = "Package could not initialize.";
            AppendLog("ERROR: " + ex.Message);
            MessageBox.Show(this, ex.Message, "Benchmark package error",
                MessageBoxButtons.OK, MessageBoxIcon.Error);
        }

        FormClosing += (_, e) => {
            if (running) {
                e.Cancel = true;
                MessageBox.Show(this, "The benchmark is still running. Let the tests finish before closing.",
                    "Benchmark in progress", MessageBoxButtons.OK, MessageBoxIcon.Information);
            }
        };
    }

    private string ExtractRunners()
    {
        var destination = Path.Combine(Path.GetTempPath(), "NEW1_IK_Benchmark",
            "runtime-" + Environment.ProcessId.ToString(CultureInfo.InvariantCulture));
        if (Directory.Exists(destination))
            Directory.Delete(destination, recursive: true);
        Directory.CreateDirectory(destination);

        using var resource = Assembly.GetExecutingAssembly()
            .GetManifestResourceStream("IKBenchmark.runners.zip")
            ?? throw new InvalidOperationException("The benchmark runners are missing from this executable.");
        ZipFile.ExtractToDirectory(resource, destination);

        var upstream = Path.Combine(destination, "upstream", "inference_llama_cpp_matched_bench.exe");
        var ik = Path.Combine(destination, "ik", "inference_ik_matched_bench.exe");
        if (!File.Exists(upstream) || !File.Exists(ik))
            throw new FileNotFoundException("The packaged benchmark runner files are incomplete.");
        return destination;
    }

    private void ChooseModel()
    {
        using var dialog = new OpenFileDialog {
            Title = "Select the Qwen3.5 0.8B Q4_K_M GGUF model",
            Filter = "GGUF model (*.gguf)|*.gguf|All files (*.*)|*.*",
            CheckFileExists = true, Multiselect = false
        };
        if (dialog.ShowDialog(this) != DialogResult.OK)
            return;

        var info = new FileInfo(dialog.FileName);
        if (info.Length < 100L * 1024L * 1024L) {
            MessageBox.Show(this, "That file is too small for the expected Qwen3.5 0.8B GGUF. Select the Q4_K_M model file.",
                "Unexpected model file", MessageBoxButtons.OK, MessageBoxIcon.Warning);
            return;
        }
        selectedModel = info.FullName;
        modelPathBox.Text = selectedModel;
        runButton.Enabled = !string.IsNullOrWhiteSpace(runtimeRoot);
        AppendLog("Selected model: " + selectedModel);
    }

    private async Task RunBenchmarkAsync()
    {
        if (running || selectedModel is null)
            return;

        running = true;
        runButton.Enabled = false;
        openResultsButton.Enabled = false;
        statusLabel.Text = "Running matched tests…";
        lastResultsDirectory = Path.Combine(
            Environment.GetFolderPath(Environment.SpecialFolder.MyDocuments),
            "NEW_1 IK Benchmark " + DateTime.Now.ToString("yyyyMMdd-HHmmss", CultureInfo.InvariantCulture));
        Directory.CreateDirectory(lastResultsDirectory);

        try {
            AppendLog("");
            AppendLog("Starting target-PC benchmark.");
            AppendLog("Threads: 4 | Repetitions: 5 | GPU layers: 0 | AVX-512: disabled");
            AppendLog("Results folder: " + lastResultsDirectory);
            await RunWorkloadAsync("short", 512, 128);
            await RunWorkloadAsync("long", 1036, 256);

            var report = BuildFinalReport();
            await File.WriteAllTextAsync(Path.Combine(lastResultsDirectory, "benchmark-comparison.md"),
                report, new UTF8Encoding(false));
            AppendLog("");
            AppendLog("Both workloads completed.");
            AppendLog(report);
            statusLabel.Text = "Complete — results saved in Documents.";
            openResultsButton.Enabled = true;
            MessageBox.Show(this, "The matched benchmark is complete.\n\nResults were saved to:\n" + lastResultsDirectory,
                "Benchmark complete", MessageBoxButtons.OK, MessageBoxIcon.Information);
        }
        catch (Exception ex) {
            AppendLog("");
            AppendLog("BENCHMARK FAILED: " + ex.Message);
            statusLabel.Text = "Failed — see log below.";
            openResultsButton.Enabled = Directory.Exists(lastResultsDirectory);
            MessageBox.Show(this, ex.Message + "\n\nAny completed raw outputs remain in:\n" + lastResultsDirectory,
                "Benchmark failed", MessageBoxButtons.OK, MessageBoxIcon.Error);
        }
        finally {
            running = false;
            runButton.Enabled = selectedModel is not null && !string.IsNullOrWhiteSpace(runtimeRoot);
        }
    }

    private async Task RunWorkloadAsync(string name, int promptTokens, int decodeSteps)
    {
        var folder = Path.Combine(lastResultsDirectory!, name);
        Directory.CreateDirectory(folder);
        AppendLog("");
        AppendLog("=== " + name.ToUpperInvariant() + ": " + promptTokens + " prompt tokens, " +
                  decodeSteps + " decode steps ===");

        statusLabel.Text = "Running llama.cpp — " + name + "…";
        var upstreamExe = Path.Combine(runtimeRoot, "upstream", "inference_llama_cpp_matched_bench.exe");
        var upstream = await RunEngineAsync(upstreamExe, folder, "upstream", promptTokens, decodeSteps);

        statusLabel.Text = "Running IK llama — " + name + "…";
        var ikExe = Path.Combine(runtimeRoot, "ik", "inference_ik_matched_bench.exe");
        var ik = await RunEngineAsync(ikExe, folder, "ik", promptTokens, decodeSteps);

        var comparison = Compare(upstream, ik, promptTokens, decodeSteps);
        await File.WriteAllTextAsync(Path.Combine(folder, "comparison.md"), comparison, new UTF8Encoding(false));
        AppendLog(comparison);
    }

    private async Task<Dictionary<string, string>> RunEngineAsync(
        string executable, string outputFolder, string name, int promptTokens, int decodeSteps)
    {
        AppendLog("Running " + name + "…");
        var start = new ProcessStartInfo {
            FileName = executable,
            WorkingDirectory = Path.GetDirectoryName(executable)!,
            UseShellExecute = false,
            CreateNoWindow = true,
            RedirectStandardOutput = true,
            RedirectStandardError = true
        };
        start.ArgumentList.Add(selectedModel!);
        start.ArgumentList.Add(Threads.ToString(CultureInfo.InvariantCulture));
        start.ArgumentList.Add(promptTokens.ToString(CultureInfo.InvariantCulture));
        start.ArgumentList.Add(decodeSteps.ToString(CultureInfo.InvariantCulture));
        start.ArgumentList.Add(Repetitions.ToString(CultureInfo.InvariantCulture));

        using var process = new Process { StartInfo = start };
        if (!process.Start())
            throw new InvalidOperationException("Could not start " + name + ".");

        var stdoutTask = process.StandardOutput.ReadToEndAsync();
        var stderrTask = process.StandardError.ReadToEndAsync();
        await process.WaitForExitAsync();
        var stdout = await stdoutTask;
        var stderr = await stderrTask;

        await File.WriteAllTextAsync(Path.Combine(outputFolder, name + ".txt"), stdout, new UTF8Encoding(false));
        await File.WriteAllTextAsync(Path.Combine(outputFolder, name + "-stderr.txt"), stderr, new UTF8Encoding(false));
        if (process.ExitCode != 0) {
            var detail = stderr.Length > 10000 ? stderr[^10000..] : stderr;
            throw new InvalidOperationException(name + " exited with code " +
                process.ExitCode.ToString(CultureInfo.InvariantCulture) + ".\n" + detail);
        }

        AppendLog(name + " finished.");
        return ParseResult(stdout, name);
    }

    private static Dictionary<string, string> ParseResult(string output, string label)
    {
        var result = new Dictionary<string, string>(StringComparer.Ordinal);
        foreach (var line in output.Split(new[] { '\r', '\n' }, StringSplitOptions.RemoveEmptyEntries)) {
            var parts = line.Split('=', 2);
            if (parts.Length == 2)
                result[parts[0].Trim()] = parts[1].Trim();
        }
        var required = new[] {
            "MATCHED_PROMPT_TOKENS", "MATCHED_TOKEN_HASH", "MATCHED_DECODE_STEPS",
            "MATCHED_REPETITIONS", "MATCHED_PREFILL_MS", "MATCHED_PREFILL_TOKENS_PER_SECOND",
            "MATCHED_DECODE_MS", "MATCHED_DECODE_TOKENS_PER_SECOND"
        };
        var missing = required.Where(key => !result.ContainsKey(key)).ToArray();
        if (missing.Length != 0)
            throw new InvalidDataException(label + " output is missing: " + string.Join(", ", missing));
        return result;
    }

    private static string Compare(
        Dictionary<string, string> upstream, Dictionary<string, string> ik,
        int promptTokens, int decodeSteps)
    {
        foreach (var key in new[] { "MATCHED_PROMPT_TOKENS", "MATCHED_TOKEN_HASH",
                                    "MATCHED_DECODE_STEPS", "MATCHED_REPETITIONS" }) {
            if (upstream[key] != ik[key])
                throw new InvalidDataException("The two engines did not run the same token workload (" + key + ").");
        }

        var prefillBase = Number(upstream, "MATCHED_PREFILL_TOKENS_PER_SECOND");
        var prefillIk = Number(ik, "MATCHED_PREFILL_TOKENS_PER_SECOND");
        var decodeBase = Number(upstream, "MATCHED_DECODE_TOKENS_PER_SECOND");
        var decodeIk = Number(ik, "MATCHED_DECODE_TOKENS_PER_SECOND");
        if (prefillBase <= 0 || prefillIk <= 0 || decodeBase <= 0 || decodeIk <= 0)
            throw new InvalidDataException("A benchmark returned an invalid throughput value.");

        return string.Join(Environment.NewLine, new[] {
            "### " + promptTokens + "-token prompt / " + decodeSteps + "-step decode",
            "",
            "| Metric | llama.cpp | IK llama | IK change |",
            "|---|---:|---:|---:|",
            "| Prefill tokens/s | " + F(prefillBase) + " | " + F(prefillIk) + " | " + Pct(prefillIk / prefillBase - 1) + " |",
            "| Decode tokens/s | " + F(decodeBase) + " | " + F(decodeIk) + " | " + Pct(decodeIk / decodeBase - 1) + " |",
            "| Prefill ms | " + upstream["MATCHED_PREFILL_MS"] + " | " + ik["MATCHED_PREFILL_MS"] + " | — |",
            "| Decode ms | " + upstream["MATCHED_DECODE_MS"] + " | " + ik["MATCHED_DECODE_MS"] + " | — |",
            "",
            "Token hash: " + upstream["MATCHED_TOKEN_HASH"] + ". Token hash, prompt length, decode steps, and repetitions match."
        });
    }

    private string BuildFinalReport()
    {
        var shortReport = File.ReadAllText(Path.Combine(lastResultsDirectory!, "short", "comparison.md"));
        var longReport = File.ReadAllText(Path.Combine(lastResultsDirectory!, "long", "comparison.md"));
        return string.Join(Environment.NewLine, new[] {
            "# NEW_1 target-PC IK vs llama.cpp benchmark",
            "",
            "Model: " + selectedModel,
            "Threads: 4; repetitions: 5; GPU layers: 0; AVX-512 disabled.",
            "Both binaries use the same AVX2/FMA build profile and the same GGUF.",
            "",
            shortReport, "", longReport, "",
            "These results were measured on this PC, not a hosted runner."
        });
    }

    private static double Number(Dictionary<string, string> result, string key) =>
        double.Parse(result[key], CultureInfo.InvariantCulture);
    private static string F(double value) => value.ToString("0.00", CultureInfo.InvariantCulture);
    private static string Pct(double change) =>
        (change >= 0 ? "+" : "") + (change * 100).ToString("0.0", CultureInfo.InvariantCulture) + "%";

    private void OpenResults()
    {
        if (lastResultsDirectory is null || !Directory.Exists(lastResultsDirectory))
            return;
        Process.Start(new ProcessStartInfo {
            FileName = "explorer.exe",
            Arguments = "\"" + lastResultsDirectory + "\"",
            UseShellExecute = true
        });
    }

    private void AppendLog(string message)
    {
        logBox.AppendText(message + Environment.NewLine);
        logBox.SelectionStart = logBox.TextLength;
        logBox.ScrollToCaret();
    }
}
