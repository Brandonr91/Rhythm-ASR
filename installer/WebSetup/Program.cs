using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Drawing;
using System.IO;
using System.IO.Compression;
using System.Net;
using System.Net.Http;
using System.Reflection;
using System.Runtime.InteropServices;
using System.Security.Cryptography;
using System.Text;
using System.Text.RegularExpressions;
using System.Threading;
using System.Threading.Tasks;
using System.Web.Script.Serialization;
using System.Windows.Forms;
using Microsoft.Win32;

[assembly: AssemblyTitle("Rhythm-ASR Web Setup")]
[assembly: AssemblyDescription("Per-user live web bootstrapper for Rhythm-ASR")]
[assembly: AssemblyCompany("Rhythm-ASR")]
[assembly: AssemblyProduct("Rhythm-ASR")]
[assembly: AssemblyVersion("2.1.0.0")]
[assembly: AssemblyFileVersion("2.1.0.0")]

namespace RhythmAsr.WebSetup
{
    internal sealed class SetupOptions
    {
        public bool Headless { get; set; }
        public bool PrintPlan { get; set; }
        public bool Uninstall { get; set; }
        public bool PurgeUserData { get; set; }
        public bool NoRegistry { get; set; }
        public bool CreateStartMenuShortcut { get; set; }
        public bool CreateDesktopShortcut { get; set; }
        public bool LaunchAfterInstall { get; set; }
        public bool SkipModels { get; set; }
        public bool SkipPip { get; set; }
        public bool PreserveTierOnNoGpu { get; set; }
        public string InstallDir { get; set; }
        public string Tier { get; set; }
        public string UiMode { get; set; }
        public string LocalZip { get; set; }
        public string LocalSha256 { get; set; }
        public string PythonExe { get; set; }
        public string ReleaseApiUrl { get; set; }

        public SetupOptions()
        {
            string localApp = Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData);
            InstallDir = Path.Combine(localApp, "Programs", "Rhythm-ASR");
            Tier = "auto";
            UiMode = "hosted_pwa";
            CreateStartMenuShortcut = true;
            CreateDesktopShortcut = false;
            LaunchAfterInstall = true;
            LocalZip = "";
            LocalSha256 = "";
            PythonExe = "";
            ReleaseApiUrl = "https://api.github.com/repos/Brandonr91/Rhythm-ASR/releases/latest";
        }
    }

    internal sealed class HardwareInfo
    {
        public string GpuName { get; set; }
        public int VramMb { get; set; }
        public string RecommendedTier { get; set; }

        public HardwareInfo()
        {
            GpuName = "";
            VramMb = 0;
            RecommendedTier = "cpu";
        }
    }

    internal static class InstallerCore
    {
        public const string InstallerVersion = "2.1.0";
        public const string InstallMarkerFile = ".rhythm-asr-install";
        public const string UninstallRegKey = @"Software\Microsoft\Windows\CurrentVersion\Uninstall\Rhythm-ASR";

        // Official Python Software Foundation CPython 3.13.17 win-x64 NuGet package + pinned SHA-512
        public const string PortablePythonUrl = "https://api.nuget.org/v3-flatcontainer/python/3.13.17/python.3.13.17.nupkg";
        public const string PortablePythonSha512 =
            "0e667928bb4f19573c6cd88f65133b2e07b243a5c716f335b56aa66bb9ec6f8" +
            "2328256d22c3a29e23a0276ac5c6a6d786211feab524890ad1e56629196c6b29c";

        private static readonly HashSet<string> TrustedHttpsHosts = new HashSet<string>(StringComparer.OrdinalIgnoreCase)
        {
            "api.github.com",
            "github.com",
            "objects.githubusercontent.com",
            "release-assets.githubusercontent.com",
            "codeload.github.com",
            "api.nuget.org",
            "globalcdn.nuget.org"
        };

        private static readonly HashSet<string> ProtectedTopFiles = new HashSet<string>(StringComparer.OrdinalIgnoreCase)
        {
            "config.json",
            "voiceprints.json",
            "bridge_token.secret"
        };

        private static readonly string[] ProtectedDirPrefixes = new string[]
        {
            "transcripts/",
            "telemetry/",
            "models/",
            ".venv/",
            "runtime/"
        };

        private static readonly string[] KnownManagedDirs = new string[]
        {
            ".venv",
            "runtime",
            "models",
            "web",
            "vocab_packs",
            "docs",
            "scripts",
            "installer",
            "__pycache__"
        };

        private static readonly string[] KnownManagedFilePatterns = new string[]
        {
            "*.py",
            "*.md",
            "*.ico",
            "launch.bat",
            "setup.ps1",
            "requirements.txt",
            "requirements-cpu.txt",
            "config.example.json",
            "LICENSE",
            ".gitignore",
            ".gitattributes",
            InstallMarkerFile
        };

        public static void ConfigureTls()
        {
            try
            {
                ServicePointManager.SecurityProtocol = SecurityProtocolType.Tls12 | (SecurityProtocolType)12288;
            }
            catch
            {
                ServicePointManager.SecurityProtocol = SecurityProtocolType.Tls12;
            }
        }

        public static HardwareInfo DetectHardware()
        {
            HardwareInfo info = new HardwareInfo();
            try
            {
                ProcessStartInfo psi = new ProcessStartInfo
                {
                    FileName = "nvidia-smi",
                    Arguments = "--query-gpu=name,memory.total --format=csv,noheader,nounits",
                    UseShellExecute = false,
                    RedirectStandardOutput = true,
                    RedirectStandardError = true,
                    CreateNoWindow = true
                };
                using (Process p = Process.Start(psi))
                {
                    if (p != null)
                    {
                        string output = p.StandardOutput.ReadToEnd();
                        if (p.WaitForExit(3500) && p.ExitCode == 0 && !string.IsNullOrWhiteSpace(output))
                        {
                            string[] lines = output.Split(new char[] { '\r', '\n' }, StringSplitOptions.RemoveEmptyEntries);
                            if (lines.Length > 0)
                            {
                                string[] parts = lines[0].Split(',');
                                if (parts.Length >= 2)
                                {
                                    info.GpuName = parts[0].Trim();
                                    double vramD;
                                    if (double.TryParse(parts[1].Trim(), System.Globalization.NumberStyles.Float,
                                        System.Globalization.CultureInfo.InvariantCulture, out vramD))
                                    {
                                        info.VramMb = Math.Max(0, (int)Math.Round(vramD));
                                    }
                                }
                            }
                        }
                    }
                }
            }
            catch
            {
                // Non-NVIDIA system: default to CPU tier
            }

            if (info.VramMb >= 11500)
            {
                info.RecommendedTier = "best";
            }
            else if (info.VramMb >= 7500)
            {
                info.RecommendedTier = "balanced";
            }
            else if (info.VramMb >= 3500)
            {
                info.RecommendedTier = "eco";
            }
            else
            {
                info.RecommendedTier = "cpu";
            }
            return info;
        }

        public static void EnsureTrustedHttpsUri(Uri uri)
        {
            if (uri == null || !string.Equals(uri.Scheme, "https", StringComparison.OrdinalIgnoreCase))
            {
                throw new InvalidOperationException("Blocked non-HTTPS download URL.");
            }
            if (!TrustedHttpsHosts.Contains(uri.Host))
            {
                throw new InvalidOperationException("Blocked untrusted download host: " + uri.Host);
            }
        }

        public static string ComputeFileHashHex(string filePath, string algoName)
        {
            HashAlgorithm algo;
            if (string.Equals(algoName, "SHA512", StringComparison.OrdinalIgnoreCase))
            {
                algo = SHA512.Create();
            }
            else
            {
                algo = SHA256.Create();
            }
            using (algo)
            using (FileStream fs = File.OpenRead(filePath))
            {
                byte[] hash = algo.ComputeHash(fs);
                StringBuilder sb = new StringBuilder(hash.Length * 2);
                for (int i = 0; i < hash.Length; i++)
                {
                    sb.Append(hash[i].ToString("x2"));
                }
                return sb.ToString();
            }
        }

        private static bool ConstantTimeHexEquals(string expectedHex, string actualHex)
        {
            if (string.IsNullOrEmpty(expectedHex) || string.IsNullOrEmpty(actualHex))
            {
                return false;
            }
            string a = expectedHex.Trim().ToLowerInvariant();
            string b = actualHex.Trim().ToLowerInvariant();
            if (a.Length != b.Length)
            {
                return false;
            }
            int diff = 0;
            for (int i = 0; i < a.Length; i++)
            {
                diff |= (a[i] ^ b[i]);
            }
            return diff == 0;
        }

        private static async Task<HttpResponseMessage> SendPinnedGetAsync(
            HttpClient http,
            string url,
            string acceptHeader,
            HttpCompletionOption completion,
            CancellationToken ct)
        {
            Uri currentUri = new Uri(url);
            for (int hop = 0; hop <= 5; hop++)
            {
                EnsureTrustedHttpsUri(currentUri);
                HttpRequestMessage req = new HttpRequestMessage(HttpMethod.Get, currentUri);
                req.Headers.UserAgent.ParseAdd("Rhythm-ASR-WebSetup/" + InstallerVersion);
                if (!string.IsNullOrEmpty(acceptHeader))
                {
                    req.Headers.Accept.ParseAdd(acceptHeader);
                }

                HttpResponseMessage resp = await http.SendAsync(req, completion, ct);
                req.Dispose();
                int code = (int)resp.StatusCode;
                if (code == 301 || code == 302 || code == 303 || code == 307 || code == 308)
                {
                    Uri loc = resp.Headers.Location;
                    resp.Dispose();
                    if (loc == null)
                    {
                        throw new InvalidOperationException("HTTP redirect missing Location header.");
                    }
                    currentUri = loc.IsAbsoluteUri ? loc : new Uri(currentUri, loc);
                    EnsureTrustedHttpsUri(currentUri);
                    continue;
                }
                if (resp.RequestMessage != null && resp.RequestMessage.RequestUri != null)
                {
                    EnsureTrustedHttpsUri(resp.RequestMessage.RequestUri);
                }
                resp.EnsureSuccessStatusCode();
                return resp;
            }
            throw new InvalidOperationException("Too many HTTP redirects (> 5) while downloading " + url);
        }

        public static async Task DownloadVerifiedHttpsAsync(
            HttpClient http,
            string url,
            string destFile,
            string expectedHashHex,
            string hashAlgo,
            Action<string> log,
            Action<int> progressPct,
            CancellationToken ct)
        {
            string partial = destFile + ".partial";
            if (File.Exists(partial))
            {
                File.Delete(partial);
            }

            using (HttpResponseMessage resp = await SendPinnedGetAsync(
                http,
                url,
                "",
                HttpCompletionOption.ResponseHeadersRead,
                ct))
            {
                long total = resp.Content.Headers.ContentLength.HasValue
                    ? resp.Content.Headers.ContentLength.Value
                    : -1L;
                long readTotal = 0;
                int lastPct = -1;

                using (Stream net = await resp.Content.ReadAsStreamAsync())
                using (FileStream outFs = new FileStream(partial, FileMode.Create, FileAccess.Write, FileShare.None))
                {
                    byte[] buf = new byte[65536];
                    while (true)
                    {
                        ct.ThrowIfCancellationRequested();
                        int n = await net.ReadAsync(buf, 0, buf.Length, ct);
                        if (n <= 0)
                        {
                            break;
                        }
                        await outFs.WriteAsync(buf, 0, n, ct);
                        readTotal += n;
                        if (total > 0 && progressPct != null)
                        {
                            int pct = (int)Math.Min(100L, (readTotal * 100L) / total);
                            if (pct != lastPct)
                            {
                                lastPct = pct;
                                progressPct(pct);
                            }
                        }
                    }
                }
            }

            if (!string.IsNullOrEmpty(expectedHashHex))
            {
                string actual = ComputeFileHashHex(partial, hashAlgo);
                if (!ConstantTimeHexEquals(expectedHashHex, actual))
                {
                    try { File.Delete(partial); } catch { }
                    throw new InvalidOperationException(
                        string.Format("{0} verification failed for {1} (expected {2}, got {3}).",
                            hashAlgo, Path.GetFileName(destFile), expectedHashHex, actual));
                }
                if (log != null)
                {
                    log(string.Format("[ok] Verified {0} digest for {1}", hashAlgo, Path.GetFileName(destFile)));
                }
            }

            if (File.Exists(destFile))
            {
                File.Delete(destFile);
            }
            File.Move(partial, destFile);
        }

        private static bool IsProtectedUserPath(string normalizedRel)
        {
            if (ProtectedTopFiles.Contains(normalizedRel))
            {
                return true;
            }
            for (int i = 0; i < ProtectedDirPrefixes.Length; i++)
            {
                if (normalizedRel.StartsWith(ProtectedDirPrefixes[i], StringComparison.OrdinalIgnoreCase))
                {
                    return true;
                }
            }
            return false;
        }

        public static void ExtractZipSafely(
            string zipPath,
            string destDir,
            string requiredSubPrefix,
            bool protectExistingUserData,
            Action<string> log)
        {
            Directory.CreateDirectory(destDir);
            string destFull = Path.GetFullPath(destDir);
            if (!destFull.EndsWith(Path.DirectorySeparatorChar.ToString()))
            {
                destFull += Path.DirectorySeparatorChar;
            }

            int preservedCount = 0;
            int extractedCount = 0;

            using (ZipArchive archive = ZipFile.OpenRead(zipPath))
            {
                foreach (ZipArchiveEntry entry in archive.Entries)
                {
                    string rawName = entry.FullName.Replace('\\', '/');
                    if (string.IsNullOrEmpty(rawName))
                    {
                        continue;
                    }
                    if (!string.IsNullOrEmpty(requiredSubPrefix))
                    {
                        if (!rawName.StartsWith(requiredSubPrefix, StringComparison.OrdinalIgnoreCase))
                        {
                            continue;
                        }
                        rawName = rawName.Substring(requiredSubPrefix.Length);
                    }
                    rawName = rawName.TrimStart('/');
                    if (string.IsNullOrEmpty(rawName))
                    {
                        continue;
                    }
                    if (rawName.Contains(":"))
                    {
                        throw new InvalidOperationException("Blocked invalid colon in zip entry: " + entry.FullName);
                    }

                    bool isDir = rawName.EndsWith("/");
                    string osRel = rawName.TrimEnd('/').Replace('/', Path.DirectorySeparatorChar);
                    string targetFull = Path.GetFullPath(Path.Combine(destFull, osRel));
                    if (!targetFull.StartsWith(destFull, StringComparison.OrdinalIgnoreCase))
                    {
                        throw new InvalidOperationException("Blocked zip path traversal entry: " + entry.FullName);
                    }

                    if (isDir)
                    {
                        Directory.CreateDirectory(targetFull);
                        continue;
                    }

                    string normRel = rawName.TrimEnd('/');
                    if (protectExistingUserData && IsProtectedUserPath(normRel) && File.Exists(targetFull))
                    {
                        preservedCount++;
                        continue;
                    }

                    string parentDir = Path.GetDirectoryName(targetFull);
                    if (!string.IsNullOrEmpty(parentDir))
                    {
                        Directory.CreateDirectory(parentDir);
                    }
                    entry.ExtractToFile(targetFull, true);
                    extractedCount++;
                }
            }

            if (log != null)
            {
                log(string.Format("[ok] Extracted {0} file(s) ({1} user file(s) preserved).", extractedCount, preservedCount));
            }
        }

        private static bool ProbePythonCandidate(string exe, string prefixArgs, out string resolvedExe)
        {
            resolvedExe = "";
            try
            {
                if (exe.IndexOf(@"\Microsoft\WindowsApps\", StringComparison.OrdinalIgnoreCase) >= 0)
                {
                    return false;
                }
                string probeArg = (string.IsNullOrEmpty(prefixArgs) ? "" : prefixArgs + " ") +
                    "-c \"import sys, venv; print(sys.version_info[0]); print(sys.version_info[1]); print(sys.executable)\"";
                ProcessStartInfo psi = new ProcessStartInfo
                {
                    FileName = exe,
                    Arguments = probeArg,
                    UseShellExecute = false,
                    RedirectStandardOutput = true,
                    RedirectStandardError = true,
                    CreateNoWindow = true
                };
                using (Process p = Process.Start(psi))
                {
                    if (p == null)
                    {
                        return false;
                    }
                    string stdout = p.StandardOutput.ReadToEnd();
                    if (!p.WaitForExit(5000) || p.ExitCode != 0)
                    {
                        return false;
                    }
                    string[] lines = stdout.Split(new char[] { '\r', '\n' }, StringSplitOptions.RemoveEmptyEntries);
                    if (lines.Length < 3)
                    {
                        return false;
                    }
                    int major;
                    int minor;
                    if (!int.TryParse(lines[0].Trim(), out major) || !int.TryParse(lines[1].Trim(), out minor))
                    {
                        return false;
                    }
                    string realPath = lines[2].Trim();
                    if (major != 3 || minor < 11 || minor > 13)
                    {
                        return false;
                    }
                    if (string.IsNullOrEmpty(realPath) || !File.Exists(realPath) ||
                        realPath.IndexOf(@"\Microsoft\WindowsApps\", StringComparison.OrdinalIgnoreCase) >= 0)
                    {
                        return false;
                    }
                    resolvedExe = realPath;
                    return true;
                }
            }
            catch
            {
                return false;
            }
        }

        public static string FindUsablePython(string installDir, string explicitPythonExe)
        {
            string resolved;
            if (!string.IsNullOrWhiteSpace(explicitPythonExe))
            {
                if (!File.Exists(explicitPythonExe) || !ProbePythonCandidate(explicitPythonExe, "", out resolved))
                {
                    throw new InvalidOperationException("Specified --python-exe is not a valid Python 3.11-3.13 binary: " + explicitPythonExe);
                }
                return resolved;
            }

            string portablePy = Path.Combine(installDir, "runtime", "python", "python.exe");
            if (File.Exists(portablePy) && ProbePythonCandidate(portablePy, "", out resolved))
            {
                return resolved;
            }

            string[] pyVersions = new string[] { "-3.13", "-3.12", "-3.11" };
            for (int i = 0; i < pyVersions.Length; i++)
            {
                if (ProbePythonCandidate("py", pyVersions[i], out resolved))
                {
                    return resolved;
                }
            }

            if (ProbePythonCandidate("python", "", out resolved))
            {
                return resolved;
            }
            return "";
        }

        private static string ParseSha256SumsForFile(string sumsText, string targetFileName)
        {
            string[] lines = sumsText.Split(new char[] { '\r', '\n' }, StringSplitOptions.RemoveEmptyEntries);
            Regex rx = new Regex(@"^([0-9a-fA-F]{64})\s+\*?(.+)$");
            for (int i = 0; i < lines.Length; i++)
            {
                Match m = rx.Match(lines[i].Trim());
                if (!m.Success)
                {
                    continue;
                }
                string hash = m.Groups[1].Value.ToLowerInvariant();
                string fname = Path.GetFileName(m.Groups[2].Value.Trim());
                if (string.Equals(fname, targetFileName, StringComparison.OrdinalIgnoreCase))
                {
                    return hash;
                }
            }
            return "";
        }

        private static async Task<Tuple<string, string, string>> ResolveLatestAppAssetAsync(
            HttpClient http,
            string releaseApiUrl,
            Action<string> log,
            CancellationToken ct)
        {
            string json;
            using (HttpResponseMessage resp = await SendPinnedGetAsync(
                http,
                releaseApiUrl,
                "application/vnd.github+json",
                HttpCompletionOption.ResponseContentRead,
                ct))
            {
                json = await resp.Content.ReadAsStringAsync();
            }

            JavaScriptSerializer ser = new JavaScriptSerializer { MaxJsonLength = 8 * 1024 * 1024 };
            Dictionary<string, object> root = ser.Deserialize<Dictionary<string, object>>(json);
            if (root == null || !root.ContainsKey("assets"))
            {
                throw new InvalidOperationException("GitHub release metadata did not include assets.");
            }

            object[] assets = root["assets"] as object[];
            if (assets == null)
            {
                System.Collections.ArrayList list = root["assets"] as System.Collections.ArrayList;
                if (list != null)
                {
                    assets = list.ToArray();
                }
            }
            if (assets == null || assets.Length == 0)
            {
                throw new InvalidOperationException("Latest GitHub release contains no downloadable assets.");
            }

            Regex zipRx = new Regex(@"^Rhythm-ASR-App-[A-Za-z0-9._-]+\.zip$", RegexOptions.IgnoreCase);
            string appZipName = "";
            string appZipUrl = "";
            string apiDigestHex = "";
            string sumsUrl = "";

            for (int i = 0; i < assets.Length; i++)
            {
                Dictionary<string, object> item = assets[i] as Dictionary<string, object>;
                if (item == null)
                {
                    continue;
                }
                string name = item.ContainsKey("name") && item["name"] != null ? item["name"].ToString() : "";
                string dlUrl = item.ContainsKey("browser_download_url") && item["browser_download_url"] != null
                    ? item["browser_download_url"].ToString()
                    : "";
                string digest = item.ContainsKey("digest") && item["digest"] != null ? item["digest"].ToString() : "";

                if (string.Equals(name, "SHA256SUMS.txt", StringComparison.OrdinalIgnoreCase))
                {
                    sumsUrl = dlUrl;
                }
                else if (zipRx.IsMatch(name))
                {
                    appZipName = name;
                    appZipUrl = dlUrl;
                    if (digest.StartsWith("sha256:", StringComparison.OrdinalIgnoreCase) && digest.Length == 71)
                    {
                        apiDigestHex = digest.Substring(7).ToLowerInvariant();
                    }
                }
            }

            if (string.IsNullOrEmpty(appZipUrl) || string.IsNullOrEmpty(sumsUrl))
            {
                throw new InvalidOperationException("Release is missing Rhythm-ASR-App-*.zip or SHA256SUMS.txt.");
            }

            string tempSums = Path.Combine(Path.GetTempPath(), "rhythm-asr-sums-" + Guid.NewGuid().ToString("N") + ".txt");
            try
            {
                await DownloadVerifiedHttpsAsync(http, sumsUrl, tempSums, "", "SHA256", log, null, ct);
                string sumsText = File.ReadAllText(tempSums, Encoding.UTF8);
                string expectedSha = ParseSha256SumsForFile(sumsText, appZipName);
                if (string.IsNullOrEmpty(expectedSha))
                {
                    throw new InvalidOperationException("SHA256SUMS.txt did not contain an entry for " + appZipName);
                }
                if (!string.IsNullOrEmpty(apiDigestHex) && !ConstantTimeHexEquals(expectedSha, apiDigestHex))
                {
                    throw new InvalidOperationException("Release asset digest mismatch between GitHub API and SHA256SUMS.txt.");
                }
                return Tuple.Create(appZipName, appZipUrl, expectedSha);
            }
            finally
            {
                try { if (File.Exists(tempSums)) File.Delete(tempSums); } catch { }
            }
        }

        private static void SeedOrPreserveConfig(string installDir, string resolvedTier, string uiMode, Action<string> log)
        {
            string cfgPath = Path.Combine(installDir, "config.json");
            if (File.Exists(cfgPath))
            {
                if (log != null)
                {
                    log("[ok] Existing config.json detected; preserving your personal settings.");
                }
                return;
            }

            string examplePath = Path.Combine(installDir, "config.example.json");
            if (!File.Exists(examplePath))
            {
                return;
            }

            JavaScriptSerializer ser = new JavaScriptSerializer { MaxJsonLength = 2 * 1024 * 1024 };
            string raw = File.ReadAllText(examplePath, Encoding.UTF8);
            Dictionary<string, object> cfg = ser.Deserialize<Dictionary<string, object>>(raw);
            if (cfg == null)
            {
                return;
            }

            if (!string.IsNullOrEmpty(uiMode))
            {
                cfg["ui_mode"] = uiMode;
            }

            cfg["use_agc"] = true;
            cfg["speaker_id_enabled"] = true;
            cfg["speaker_use_vad"] = true;

            if (string.Equals(resolvedTier, "fast", StringComparison.OrdinalIgnoreCase))
            {
                cfg["model_preset"] = "Fast \u00b7 Cohere Nano (Multi)";
                cfg["provider"] = "cuda";
                cfg["step_chunks"] = 1;
                cfg["right_frames"] = 8;
                cfg["capture_block_ms"] = 10;
                cfg["speaker_model"] = "redimnet2_plus";
                cfg["refiner_enabled"] = true;
                cfg["refiner_model"] = "cohere-nano";
                cfg["refiner_precision"] = "fp32";
                cfg["overlay_polish_enabled"] = true;
            }
            else if (string.Equals(resolvedTier, "balanced", StringComparison.OrdinalIgnoreCase))
            {
                cfg["model_preset"] = "Balanced \u00b7 TDT v3 INT8 (Multi)";
                cfg["provider"] = "cuda";
                cfg["step_chunks"] = 2;
                cfg["right_frames"] = 16;
                cfg["capture_block_ms"] = 25;
                cfg["speaker_model"] = "redimnet2_plus";
                cfg["refiner_enabled"] = true;
                cfg["refiner_model"] = "tdt-v3";
                cfg["refiner_precision"] = "int8";
                cfg["overlay_polish_enabled"] = true;
            }
            else if (string.Equals(resolvedTier, "eco", StringComparison.OrdinalIgnoreCase))
            {
                cfg["model_preset"] = "Eco \u00b7 Low VRAM (EN)";
                cfg["provider"] = "cuda";
                cfg["step_chunks"] = 3;
                cfg["right_frames"] = 16;
                cfg["capture_block_ms"] = 25;
                cfg["speaker_model"] = "campplus";
                cfg["refiner_enabled"] = false;
                cfg["refiner_model"] = "tdt-v3";
                cfg["refiner_precision"] = "int8";
                cfg["overlay_polish_enabled"] = false;
            }
            else if (string.Equals(resolvedTier, "cpu", StringComparison.OrdinalIgnoreCase))
            {
                cfg["model_preset"] = "Eco \u00b7 Low VRAM (EN)";
                cfg["provider"] = "cpu";
                cfg["step_chunks"] = 3;
                cfg["right_frames"] = 16;
                cfg["capture_block_ms"] = 25;
                cfg["speaker_model"] = "campplus";
                cfg["refiner_enabled"] = false;
                cfg["refiner_model"] = "tdt-v3";
                cfg["refiner_precision"] = "int8";
                cfg["overlay_polish_enabled"] = false;
            }
            else
            {
                cfg["model_preset"] = "Best \u00b7 Cohere 2B (Multi)";
                cfg["provider"] = "cuda";
                cfg["step_chunks"] = 1;
                cfg["right_frames"] = 16;
                cfg["capture_block_ms"] = 10;
                cfg["speaker_model"] = "redimnet2_plus";
                cfg["refiner_enabled"] = true;
                cfg["refiner_model"] = "cohere-2b";
                cfg["refiner_precision"] = "q4f16";
                cfg["overlay_polish_enabled"] = true;
            }

            string serialized = ser.Serialize(cfg);
            File.WriteAllText(cfgPath, serialized + "\n", new UTF8Encoding(false));
            if (log != null)
            {
                log(string.Format("[ok] Created initial config.json (tier={0}, ui_mode={1}).", resolvedTier, uiMode));
            }
        }

        private static void RegisterPerUserUninstaller(string installDir, Action<string> log)
        {
            string selfExe = Process.GetCurrentProcess().MainModule.FileName;
            string uninstallExe = Path.Combine(installDir, "Rhythm-ASR-Uninstall.exe");
            if (!string.Equals(Path.GetFullPath(selfExe), Path.GetFullPath(uninstallExe), StringComparison.OrdinalIgnoreCase))
            {
                File.Copy(selfExe, uninstallExe, true);
            }
            string icoPath = Path.Combine(installDir, "rhythm-asr.ico");
            string srcIco = Path.Combine(installDir, "installer", "WebSetup", "rhythm-asr.ico");
            if (!File.Exists(icoPath) && File.Exists(srcIco))
            {
                File.Copy(srcIco, icoPath, true);
            }

            using (RegistryKey key = Registry.CurrentUser.CreateSubKey(UninstallRegKey))
            {
                if (key != null)
                {
                    key.SetValue("DisplayName", "Rhythm-ASR", RegistryValueKind.String);
                    key.SetValue("DisplayVersion", InstallerVersion, RegistryValueKind.String);
                    key.SetValue("Publisher", "Rhythm-ASR", RegistryValueKind.String);
                    key.SetValue("InstallLocation", installDir, RegistryValueKind.String);
                    key.SetValue("DisplayIcon", File.Exists(icoPath) ? icoPath : uninstallExe, RegistryValueKind.String);
                    key.SetValue("UninstallString", "\"" + uninstallExe + "\" --uninstall", RegistryValueKind.String);
                    key.SetValue("QuietUninstallString", "\"" + uninstallExe + "\" --uninstall --headless", RegistryValueKind.String);
                    key.SetValue("URLInfoAbout", "https://asr.eudaemon.cloud", RegistryValueKind.String);
                    key.SetValue("NoModify", 1, RegistryValueKind.DWord);
                    key.SetValue("NoRepair", 1, RegistryValueKind.DWord);
                }
            }
            if (log != null)
            {
                log("[ok] Registered Rhythm-ASR in Windows Installed Apps (per-user, no UAC).");
            }
        }

        private static async Task<int> RunProcessStreamingAsync(
            string fileName,
            string arguments,
            string workingDir,
            Action<string> log,
            CancellationToken ct)
        {
            ProcessStartInfo psi = new ProcessStartInfo
            {
                FileName = fileName,
                Arguments = arguments,
                WorkingDirectory = workingDir,
                UseShellExecute = false,
                RedirectStandardOutput = true,
                RedirectStandardError = true,
                CreateNoWindow = true
            };

            using (Process proc = new Process { StartInfo = psi, EnableRaisingEvents = true })
            {
                TaskCompletionSource<int> tcs = new TaskCompletionSource<int>();
                proc.OutputDataReceived += delegate(object s, DataReceivedEventArgs e)
                {
                    if (!string.IsNullOrEmpty(e.Data) && log != null)
                    {
                        log(e.Data);
                    }
                };
                proc.ErrorDataReceived += delegate(object s, DataReceivedEventArgs e)
                {
                    if (!string.IsNullOrEmpty(e.Data) && log != null)
                    {
                        log(e.Data);
                    }
                };
                proc.Exited += delegate
                {
                    try { tcs.TrySetResult(proc.ExitCode); } catch { }
                };

                if (!proc.Start())
                {
                    throw new InvalidOperationException("Could not start process: " + fileName);
                }
                proc.BeginOutputReadLine();
                proc.BeginErrorReadLine();

                using (ct.Register(delegate
                {
                    try
                    {
                        if (!proc.HasExited)
                        {
                            KillProcessTree(proc.Id);
                        }
                    }
                    catch { }
                    tcs.TrySetCanceled();
                }))
                {
                    int code = await tcs.Task;
                    proc.WaitForExit();
                    return code;
                }
            }
        }

        private static void KillProcessTree(int pid)
        {
            try
            {
                ProcessStartInfo psi = new ProcessStartInfo
                {
                    FileName = "taskkill.exe",
                    Arguments = "/PID " + pid.ToString() + " /T /F",
                    UseShellExecute = false,
                    CreateNoWindow = true,
                    RedirectStandardOutput = true,
                    RedirectStandardError = true
                };
                using (Process p = Process.Start(psi))
                {
                    if (p != null)
                    {
                        p.WaitForExit(3000);
                    }
                }
            }
            catch { }
        }

        public static void StopRunningProcessesInInstallDir(string installDir, Action<string> log)
        {
            string prefix = Path.GetFullPath(installDir).TrimEnd('\\', '/') + Path.DirectorySeparatorChar;
            string[] names = new string[] { "pythonw", "python" };
            for (int n = 0; n < names.Length; n++)
            {
                Process[] procs;
                try { procs = Process.GetProcessesByName(names[n]); }
                catch { continue; }
                for (int i = 0; i < procs.Length; i++)
                {
                    using (Process p = procs[i])
                    {
                        try
                        {
                            string exePath = p.MainModule != null ? p.MainModule.FileName : "";
                            if (!string.IsNullOrEmpty(exePath) &&
                                exePath.StartsWith(prefix, StringComparison.OrdinalIgnoreCase))
                            {
                                if (log != null)
                                {
                                    log("[info] Stopping running Rhythm-ASR process (PID " + p.Id.ToString() + ") ...");
                                }
                                KillProcessTree(p.Id);
                                p.WaitForExit(3000);
                            }
                        }
                        catch { }
                    }
                }
            }
        }

        public static async Task RunInstallAsync(
            SetupOptions opts,
            HardwareInfo hw,
            Action<string> log,
            Action<int> setProgress,
            CancellationToken ct)
        {
            ConfigureTls();
            string installDir = Path.GetFullPath(opts.InstallDir);
            ValidateSafeInstallPath(installDir, false);
            Directory.CreateDirectory(installDir);

            string resolvedTier = string.Equals(opts.Tier, "auto", StringComparison.OrdinalIgnoreCase)
                ? hw.RecommendedTier
                : opts.Tier.ToLowerInvariant();
            if (!opts.PreserveTierOnNoGpu && hw.VramMb < 3500 && !string.Equals(resolvedTier, "cpu", StringComparison.OrdinalIgnoreCase))
            {
                if (log != null)
                {
                    log("[info] No >= 3.5 GB NVIDIA GPU detected; using CPU runtime tier.");
                }
                resolvedTier = "cpu";
            }

            if (log != null)
            {
                log("Target folder: " + installDir);
                log(string.Format("Selected tier: {0} | Preferred UI: {1}", resolvedTier, opts.UiMode));
            }

            string tempWork = Path.Combine(Path.GetTempPath(), "rhythm-asr-setup-" + Guid.NewGuid().ToString("N"));
            Directory.CreateDirectory(tempWork);

            try
            {
                using (HttpClientHandler handler = new HttpClientHandler { AllowAutoRedirect = false })
                using (HttpClient http = new HttpClient(handler) { Timeout = TimeSpan.FromMinutes(10) })
                {
                    // Step 1: Acquire & SHA-256-verify Rhythm-ASR app bundle
                    if (setProgress != null) setProgress(5);
                    string zipToExtract;
                    if (!string.IsNullOrWhiteSpace(opts.LocalZip))
                    {
                        if (!File.Exists(opts.LocalZip))
                        {
                            throw new FileNotFoundException("Local app zip not found.", opts.LocalZip);
                        }
                        if (string.IsNullOrWhiteSpace(opts.LocalSha256))
                        {
                            throw new InvalidOperationException("--local-sha256 is required when using --local-zip.");
                        }
                        string gotSha = ComputeFileHashHex(opts.LocalZip, "SHA256");
                        if (!ConstantTimeHexEquals(opts.LocalSha256, gotSha))
                        {
                            throw new InvalidOperationException(
                                string.Format("SHA256 verification failed for local zip (expected {0}, got {1}).",
                                    opts.LocalSha256, gotSha));
                        }
                        if (log != null)
                        {
                            log("[ok] Verified SHA-256 digest of local bundle " + Path.GetFileName(opts.LocalZip));
                        }
                        zipToExtract = opts.LocalZip;
                    }
                    else
                    {
                        if (log != null) log("[step] Resolving latest signed release from GitHub ...");
                        Tuple<string, string, string> rel = await ResolveLatestAppAssetAsync(http, opts.ReleaseApiUrl, log, ct);
                        string dlZip = Path.Combine(tempWork, rel.Item1);
                        if (log != null) log("[step] Downloading " + rel.Item1 + " ...");
                        await DownloadVerifiedHttpsAsync(
                            http,
                            rel.Item2,
                            dlZip,
                            rel.Item3,
                            "SHA256",
                            log,
                            delegate(int p) { if (setProgress != null) setProgress(5 + (p * 15) / 100); },
                            ct);
                        zipToExtract = dlZip;
                    }

                    // Step 2: Stop any running Rhythm-ASR instance in target folder & extract app bundle preserving user files
                    if (setProgress != null) setProgress(22);
                    StopRunningProcessesInInstallDir(installDir, log);
                    ExtractZipSafely(zipToExtract, installDir, "", true, log);
                    File.WriteAllText(
                        Path.Combine(installDir, InstallMarkerFile),
                        "Rhythm-ASR " + InstallerVersion + "\n",
                        new UTF8Encoding(false));

                    // Step 3: Resolve or bootstrap per-user PSF CPython 3.13.17 (SHA-512 verified)
                    if (setProgress != null) setProgress(28);
                    string pythonExe = FindUsablePython(installDir, opts.PythonExe);
                    if (string.IsNullOrEmpty(pythonExe))
                    {
                        if (log != null)
                        {
                            log("[step] Python 3.11-3.13 not found; downloading portable PSF Python 3.13.17 (14.1 MiB) ...");
                        }
                        string nupkgPath = Path.Combine(tempWork, "python.3.13.17.nupkg");
                        await DownloadVerifiedHttpsAsync(
                            http,
                            PortablePythonUrl,
                            nupkgPath,
                            PortablePythonSha512,
                            "SHA512",
                            log,
                            delegate(int p) { if (setProgress != null) setProgress(28 + (p * 20) / 100); },
                            ct);

                        string runtimePyDir = Path.Combine(installDir, "runtime", "python");
                        ExtractZipSafely(nupkgPath, runtimePyDir, "tools/", false, log);
                        pythonExe = FindUsablePython(installDir, Path.Combine(runtimePyDir, "python.exe"));
                        if (string.IsNullOrEmpty(pythonExe))
                        {
                            throw new InvalidOperationException("Portable Python 3.13.17 extraction succeeded but runtime probe failed.");
                        }
                    }
                    if (log != null)
                    {
                        log("[ok] Using Python runtime: " + pythonExe);
                    }

                    // Step 4: Seed config.json on fresh installs only (never overwrites existing config.json)
                    SeedOrPreserveConfig(installDir, resolvedTier, opts.UiMode, log);

                    // Step 5: Execute setup.ps1 for .venv, dependencies, and tier ONNX models
                    if (setProgress != null) setProgress(52);
                    if (!opts.SkipPip)
                    {
                        string setupPs1 = Path.Combine(installDir, "setup.ps1");
                        if (!File.Exists(setupPs1))
                        {
                            throw new FileNotFoundException("setup.ps1 missing from extracted bundle.", setupPs1);
                        }
                        StringBuilder psArgs = new StringBuilder();
                        psArgs.Append("-NoProfile -ExecutionPolicy Bypass -File \"");
                        psArgs.Append(setupPs1);
                        psArgs.Append("\" -Tier ");
                        psArgs.Append(resolvedTier);
                        psArgs.Append(" -UiMode ");
                        psArgs.Append(opts.UiMode);
                        psArgs.Append(" -PythonExe \"");
                        psArgs.Append(pythonExe);
                        psArgs.Append("\"");
                        if (opts.CreateStartMenuShortcut && !opts.NoShortcutsFlag())
                        {
                            psArgs.Append(" -Shortcut");
                        }
                        if (opts.CreateDesktopShortcut && !opts.NoShortcutsFlag())
                        {
                            psArgs.Append(" -DesktopShortcut");
                        }
                        if (opts.SkipModels)
                        {
                            psArgs.Append(" -SkipModels");
                        }

                        if (log != null)
                        {
                            log("[step] Provisioning isolated .venv and " + resolvedTier + " ONNX models ...");
                        }
                        int exitCode = await RunProcessStreamingAsync(
                            "powershell.exe",
                            psArgs.ToString(),
                            installDir,
                            log,
                            ct);
                        if (exitCode != 0)
                        {
                            throw new InvalidOperationException("setup.ps1 exited with non-zero code " + exitCode.ToString());
                        }
                    }

                    // Step 6: Per-user Add/Remove Programs registration
                    if (setProgress != null) setProgress(94);
                    if (!opts.NoRegistry)
                    {
                        RegisterPerUserUninstaller(installDir, log);
                    }

                    if (setProgress != null) setProgress(100);
                    if (log != null)
                    {
                        log("[done] Rhythm-ASR " + InstallerVersion + " is ready.");
                    }

                    // Step 7: Optional post-install launch
                    if (opts.LaunchAfterInstall)
                    {
                        LaunchInstalledApp(installDir, log);
                    }
                }
            }
            finally
            {
                try
                {
                    if (Directory.Exists(tempWork))
                    {
                        Directory.Delete(tempWork, true);
                    }
                }
                catch { }
            }
        }

        public static void LaunchInstalledApp(string installDir, Action<string> log)
        {
            string venvPyw = Path.Combine(installDir, ".venv", "Scripts", "pythonw.exe");
            string overlayPy = Path.Combine(installDir, "overlay_app.py");
            if (File.Exists(venvPyw) && File.Exists(overlayPy))
            {
                ProcessStartInfo psi = new ProcessStartInfo
                {
                    FileName = venvPyw,
                    Arguments = "\"" + overlayPy + "\" --settings",
                    WorkingDirectory = installDir,
                    UseShellExecute = false
                };
                Process.Start(psi);
                if (log != null)
                {
                    log("[ok] Launched Rhythm-ASR.");
                }
            }
        }

        public static void ValidateSafeInstallPath(string fullDir, bool requireMarker)
        {
            if (string.IsNullOrWhiteSpace(fullDir) || fullDir.Length < 12)
            {
                throw new InvalidOperationException("Refusing unsafe target install directory: " + fullDir);
            }
            string root = Path.GetPathRoot(fullDir);
            if (string.Equals(fullDir.TrimEnd('\\', '/'), (root ?? "").TrimEnd('\\', '/'), StringComparison.OrdinalIgnoreCase))
            {
                throw new InvalidOperationException("Refusing drive root as install directory: " + fullDir);
            }
            Environment.SpecialFolder[] forbidden = new Environment.SpecialFolder[]
            {
                Environment.SpecialFolder.UserProfile,
                Environment.SpecialFolder.LocalApplicationData,
                Environment.SpecialFolder.ApplicationData,
                Environment.SpecialFolder.DesktopDirectory,
                Environment.SpecialFolder.MyDocuments,
                Environment.SpecialFolder.ProgramFiles,
                Environment.SpecialFolder.ProgramFilesX86,
                Environment.SpecialFolder.Windows,
                Environment.SpecialFolder.System
            };
            string trimmed = fullDir.TrimEnd('\\', '/');
            for (int i = 0; i < forbidden.Length; i++)
            {
                string sp = Environment.GetFolderPath(forbidden[i]);
                if (!string.IsNullOrEmpty(sp) &&
                    string.Equals(trimmed, sp.TrimEnd('\\', '/'), StringComparison.OrdinalIgnoreCase))
                {
                    throw new InvalidOperationException("Refusing system/profile root folder: " + fullDir);
                }
            }
            if (requireMarker && !File.Exists(Path.Combine(fullDir, InstallMarkerFile)))
            {
                throw new InvalidOperationException("Refusing uninstall: folder lacks Rhythm-ASR install marker (" + InstallMarkerFile + ").");
            }
        }

        public static void RunUninstall(SetupOptions opts, Action<string> log)
        {
            string installDir = Path.GetFullPath(opts.InstallDir);
            if (!Directory.Exists(installDir))
            {
                if (log != null) log("[info] Install directory already absent: " + installDir);
                return;
            }
            ValidateSafeInstallPath(installDir, true);
            StopRunningProcessesInInstallDir(installDir, log);

            for (int i = 0; i < KnownManagedDirs.Length; i++)
            {
                string sub = Path.Combine(installDir, KnownManagedDirs[i]);
                if (Directory.Exists(sub))
                {
                    try { Directory.Delete(sub, true); } catch { }
                }
            }

            for (int i = 0; i < KnownManagedFilePatterns.Length; i++)
            {
                string[] hits = Directory.GetFiles(installDir, KnownManagedFilePatterns[i], SearchOption.TopDirectoryOnly);
                for (int j = 0; j < hits.Length; j++)
                {
                    try { File.Delete(hits[j]); } catch { }
                }
            }

            if (opts.PurgeUserData)
            {
                string[] userFiles = new string[] { "config.json", "voiceprints.json", "bridge_token.secret" };
                for (int i = 0; i < userFiles.Length; i++)
                {
                    string uf = Path.Combine(installDir, userFiles[i]);
                    if (File.Exists(uf))
                    {
                        try { File.Delete(uf); } catch { }
                    }
                }
                string[] userDirs = new string[] { "transcripts", "telemetry", "backups" };
                for (int i = 0; i < userDirs.Length; i++)
                {
                    string ud = Path.Combine(installDir, userDirs[i]);
                    if (Directory.Exists(ud))
                    {
                        try { Directory.Delete(ud, true); } catch { }
                    }
                }
            }

            if (!opts.NoRegistry)
            {
                try { Registry.CurrentUser.DeleteSubKeyTree(UninstallRegKey, false); } catch { }
                string startLnk = Path.Combine(
                    Environment.GetFolderPath(Environment.SpecialFolder.ApplicationData),
                    @"Microsoft\Windows\Start Menu\Programs\Rhythm-ASR.lnk");
                string deskLnk = Path.Combine(
                    Environment.GetFolderPath(Environment.SpecialFolder.DesktopDirectory),
                    "Rhythm-ASR.lnk");
                try { if (File.Exists(startLnk)) File.Delete(startLnk); } catch { }
                try { if (File.Exists(deskLnk)) File.Delete(deskLnk); } catch { }
            }

            string selfExe = Process.GetCurrentProcess().MainModule.FileName;
            string uninstallExe = Path.Combine(installDir, "Rhythm-ASR-Uninstall.exe");
            if (File.Exists(uninstallExe) &&
                !string.Equals(Path.GetFullPath(selfExe), Path.GetFullPath(uninstallExe), StringComparison.OrdinalIgnoreCase))
            {
                try { File.Delete(uninstallExe); } catch { }
            }

            try
            {
                if (Directory.GetFiles(installDir).Length == 0 && Directory.GetDirectories(installDir).Length == 0)
                {
                    Directory.Delete(installDir, false);
                }
            }
            catch { }

            if (log != null)
            {
                log(opts.PurgeUserData
                    ? "[done] Uninstalled Rhythm-ASR and removed local user data."
                    : "[done] Uninstalled Rhythm-ASR (preserved config.json, voiceprints.json, and transcripts/).");
            }
        }
    }

    internal static class SetupOptionsExtensions
    {
        public static bool NoShortcutsFlag(this SetupOptions opts)
        {
            return !opts.CreateStartMenuShortcut && !opts.CreateDesktopShortcut;
        }
    }

    internal sealed class ChoiceItem
    {
        public string Value { get; set; }
        public string Label { get; set; }

        public ChoiceItem(string value, string label)
        {
            Value = value;
            Label = label;
        }

        public override string ToString()
        {
            return Label;
        }
    }

    internal sealed class SetupWizardForm : Form
    {
        private readonly SetupOptions _opts;
        private readonly HardwareInfo _hw;
        private readonly ComboBox _tierBox;
        private readonly ComboBox _uiModeBox;
        private readonly TextBox _dirBox;
        private readonly Button _btnBrowse;
        private readonly CheckBox _chkStartMenu;
        private readonly CheckBox _chkDesktop;
        private readonly CheckBox _chkLaunch;
        private readonly ProgressBar _progress;
        private readonly TextBox _logBox;
        private readonly Button _btnInstall;
        private readonly Button _btnCancel;
        private CancellationTokenSource _cts;
        private bool _installing;

        public SetupWizardForm(SetupOptions opts, HardwareInfo hw)
        {
            _opts = opts;
            _hw = hw;

            Color bgMain = Color.FromArgb(11, 14, 21);
            Color bgCard = Color.FromArgb(20, 25, 35);
            Color fgPrimary = Color.FromArgb(241, 245, 249);
            Color fgMuted = Color.FromArgb(156, 168, 188);
            Color accent = Color.FromArgb(59, 130, 246);

            Text = "Rhythm-ASR Setup";
            ClientSize = new Size(620, 535);
            FormBorderStyle = FormBorderStyle.FixedDialog;
            MaximizeBox = false;
            StartPosition = FormStartPosition.CenterScreen;
            BackColor = bgMain;
            ForeColor = fgPrimary;
            Font = new Font("Segoe UI", 9.75f, FontStyle.Regular);

            try
            {
                Icon selfIcon = Icon.ExtractAssociatedIcon(Application.ExecutablePath);
                if (selfIcon != null)
                {
                    Icon = selfIcon;
                }
            }
            catch { }

            Label title = new Label
            {
                Text = "Install Rhythm-ASR",
                Font = new Font("Segoe UI", 17f, FontStyle.Bold),
                ForeColor = fgPrimary,
                Location = new Point(24, 18),
                Size = new Size(572, 34)
            };
            Controls.Add(title);

            string hwLine = _hw.VramMb >= 3500
                ? string.Format("Detected GPU: {0} ({1} MiB VRAM) - auto-matched preset ready", _hw.GpuName, _hw.VramMb)
                : "No NVIDIA CUDA GPU detected - CPU-only laptop preset selected";
            Label sub = new Label
            {
                Text = hwLine,
                ForeColor = fgMuted,
                Location = new Point(26, 54),
                Size = new Size(570, 22)
            };
            Controls.Add(sub);

            Label lblTier = new Label
            {
                Text = "Speech & Speaker ID model tier",
                ForeColor = fgPrimary,
                Font = new Font("Segoe UI", 9.75f, FontStyle.Bold),
                Location = new Point(26, 86),
                Size = new Size(570, 20)
            };
            Controls.Add(lblTier);

            _tierBox = new ComboBox
            {
                DropDownStyle = ComboBoxStyle.DropDownList,
                BackColor = bgCard,
                ForeColor = fgPrimary,
                FlatStyle = FlatStyle.Flat,
                Location = new Point(26, 109),
                Size = new Size(568, 28)
            };
            _tierBox.Items.Add(new ChoiceItem("best", "Best - Cohere 2B + ReDimNet2-B6 (12+ GB NVIDIA VRAM)"));
            _tierBox.Items.Add(new ChoiceItem("fast", "Fast - Cohere Nano + ReDimNet2-B6 (8+ GB NVIDIA VRAM)"));
            _tierBox.Items.Add(new ChoiceItem("balanced", "Balanced - Parakeet TDT v3 INT8 + ReDimNet2-B6 (8+ GB NVIDIA VRAM)"));
            _tierBox.Items.Add(new ChoiceItem("eco", "Eco - Live Streaming + CAM++ Speaker ID (4-6 GB NVIDIA VRAM)"));
            _tierBox.Items.Add(new ChoiceItem("cpu", "CPU Only - Any Windows 10/11 Laptop or PC (0 VRAM)"));
            SelectComboValue(_tierBox, string.Equals(_opts.Tier, "auto", StringComparison.OrdinalIgnoreCase) ? _hw.RecommendedTier : _opts.Tier);
            Controls.Add(_tierBox);

            Label lblUi = new Label
            {
                Text = "Preferred control interface (Native GUI always remains in system tray)",
                ForeColor = fgPrimary,
                Font = new Font("Segoe UI", 9.75f, FontStyle.Bold),
                Location = new Point(26, 148),
                Size = new Size(570, 20)
            };
            Controls.Add(lblUi);

            _uiModeBox = new ComboBox
            {
                DropDownStyle = ComboBoxStyle.DropDownList,
                BackColor = bgCard,
                ForeColor = fgPrimary,
                FlatStyle = FlatStyle.Flat,
                Location = new Point(26, 171),
                Size = new Size(568, 28)
            };
            _uiModeBox.Items.Add(new ChoiceItem("hosted_pwa", "Hosted Web App (https://asr.eudaemon.cloud, 1-click desktop pairing)"));
            _uiModeBox.Items.Add(new ChoiceItem("local_web", "Local Web UI (http://127.0.0.1:8765, 100% offline browser)"));
            _uiModeBox.Items.Add(new ChoiceItem("native_gui", "Native Desktop GUI (100% local Windows window)"));
            SelectComboValue(_uiModeBox, _opts.UiMode);
            Controls.Add(_uiModeBox);

            Label lblDir = new Label
            {
                Text = "Per-user install folder (no administrator UAC required)",
                ForeColor = fgPrimary,
                Font = new Font("Segoe UI", 9.75f, FontStyle.Bold),
                Location = new Point(26, 210),
                Size = new Size(570, 20)
            };
            Controls.Add(lblDir);

            _dirBox = new TextBox
            {
                Text = _opts.InstallDir,
                BackColor = bgCard,
                ForeColor = fgPrimary,
                BorderStyle = BorderStyle.FixedSingle,
                Location = new Point(26, 233),
                Size = new Size(476, 26)
            };
            Controls.Add(_dirBox);

            _btnBrowse = new Button
            {
                Text = "Browse...",
                BackColor = bgCard,
                ForeColor = fgPrimary,
                FlatStyle = FlatStyle.Flat,
                Location = new Point(510, 232),
                Size = new Size(84, 28)
            };
            _btnBrowse.FlatAppearance.BorderColor = Color.FromArgb(48, 58, 78);
            _btnBrowse.Click += delegate
            {
                using (FolderBrowserDialog dlg = new FolderBrowserDialog())
                {
                    dlg.SelectedPath = _dirBox.Text;
                    if (dlg.ShowDialog(this) == DialogResult.OK && !string.IsNullOrWhiteSpace(dlg.SelectedPath))
                    {
                        _dirBox.Text = dlg.SelectedPath;
                    }
                }
            };
            Controls.Add(_btnBrowse);

            _chkStartMenu = new CheckBox
            {
                Text = "Start Menu shortcut",
                Checked = _opts.CreateStartMenuShortcut,
                ForeColor = fgPrimary,
                Location = new Point(26, 270),
                Size = new Size(180, 24)
            };
            Controls.Add(_chkStartMenu);

            _chkDesktop = new CheckBox
            {
                Text = "Desktop shortcut",
                Checked = _opts.CreateDesktopShortcut,
                ForeColor = fgPrimary,
                Location = new Point(214, 270),
                Size = new Size(160, 24)
            };
            Controls.Add(_chkDesktop);

            _chkLaunch = new CheckBox
            {
                Text = "Launch when finished",
                Checked = _opts.LaunchAfterInstall,
                ForeColor = fgPrimary,
                Location = new Point(386, 270),
                Size = new Size(208, 24)
            };
            Controls.Add(_chkLaunch);

            _progress = new ProgressBar
            {
                Minimum = 0,
                Maximum = 100,
                Value = 0,
                Style = ProgressBarStyle.Continuous,
                Location = new Point(26, 304),
                Size = new Size(568, 18)
            };
            Controls.Add(_progress);

            _logBox = new TextBox
            {
                Multiline = true,
                ReadOnly = true,
                ScrollBars = ScrollBars.Vertical,
                BackColor = bgCard,
                ForeColor = fgMuted,
                BorderStyle = BorderStyle.FixedSingle,
                Font = new Font("Consolas", 9f, FontStyle.Regular),
                Location = new Point(26, 332),
                Size = new Size(568, 138),
                Text = "Ready to install Rhythm-ASR locally. Existing voiceprints and transcripts are always preserved."
            };
            Controls.Add(_logBox);

            _btnInstall = new Button
            {
                Text = "Install Rhythm-ASR",
                BackColor = accent,
                ForeColor = Color.White,
                FlatStyle = FlatStyle.Flat,
                Font = new Font("Segoe UI", 10f, FontStyle.Bold),
                Location = new Point(330, 484),
                Size = new Size(168, 36)
            };
            _btnInstall.FlatAppearance.BorderSize = 0;
            _btnInstall.Click += async delegate { await OnInstallClickedAsync(); };
            Controls.Add(_btnInstall);

            _btnCancel = new Button
            {
                Text = "Close",
                BackColor = bgCard,
                ForeColor = fgPrimary,
                FlatStyle = FlatStyle.Flat,
                Location = new Point(506, 484),
                Size = new Size(88, 36)
            };
            _btnCancel.FlatAppearance.BorderColor = Color.FromArgb(48, 58, 78);
            _btnCancel.Click += delegate
            {
                if (_installing && _cts != null)
                {
                    _btnCancel.Enabled = false;
                    AppendLog("[info] Cancelling installation ...");
                    _cts.Cancel();
                }
                else
                {
                    Close();
                }
            };
            Controls.Add(_btnCancel);

            FormClosing += delegate(object sender, FormClosingEventArgs e)
            {
                if (_installing && _cts != null && !_cts.IsCancellationRequested)
                {
                    e.Cancel = true;
                    _cts.Cancel();
                }
            };
        }

        private static void SelectComboValue(ComboBox box, string target)
        {
            for (int i = 0; i < box.Items.Count; i++)
            {
                ChoiceItem ci = box.Items[i] as ChoiceItem;
                if (ci != null && string.Equals(ci.Value, target, StringComparison.OrdinalIgnoreCase))
                {
                    box.SelectedIndex = i;
                    return;
                }
            }
            if (box.Items.Count > 0)
            {
                box.SelectedIndex = 0;
            }
        }

        private void AppendLog(string line)
        {
            if (IsDisposed) return;
            if (InvokeRequired)
            {
                try { BeginInvoke(new Action<string>(AppendLog), line); } catch { }
                return;
            }
            if (_logBox.TextLength > 0)
            {
                _logBox.AppendText(Environment.NewLine);
            }
            _logBox.AppendText(line);
        }

        private void UpdateProgress(int pct)
        {
            if (IsDisposed) return;
            if (InvokeRequired)
            {
                try { BeginInvoke(new Action<int>(UpdateProgress), pct); } catch { }
                return;
            }
            _progress.Value = Math.Max(0, Math.Min(100, pct));
        }

        private void SetControlsEnabled(bool enabled)
        {
            _tierBox.Enabled = enabled;
            _uiModeBox.Enabled = enabled;
            _dirBox.Enabled = enabled;
            _btnBrowse.Enabled = enabled;
            _chkStartMenu.Enabled = enabled;
            _chkDesktop.Enabled = enabled;
            _chkLaunch.Enabled = enabled;
            _btnInstall.Enabled = enabled;
            _btnCancel.Text = enabled ? "Close" : "Cancel";
            _btnCancel.Enabled = true;
        }

        private async Task OnInstallClickedAsync()
        {
            ChoiceItem tierItem = _tierBox.SelectedItem as ChoiceItem;
            ChoiceItem uiItem = _uiModeBox.SelectedItem as ChoiceItem;
            _opts.Tier = tierItem != null ? tierItem.Value : _hw.RecommendedTier;
            _opts.UiMode = uiItem != null ? uiItem.Value : "hosted_pwa";
            _opts.InstallDir = _dirBox.Text.Trim();
            _opts.CreateStartMenuShortcut = _chkStartMenu.Checked;
            _opts.CreateDesktopShortcut = _chkDesktop.Checked;
            _opts.LaunchAfterInstall = _chkLaunch.Checked;

            _logBox.Clear();
            _progress.Value = 0;
            _installing = true;
            _cts = new CancellationTokenSource();
            SetControlsEnabled(false);

            try
            {
                await InstallerCore.RunInstallAsync(_opts, _hw, AppendLog, UpdateProgress, _cts.Token);
                _installing = false;
                SetControlsEnabled(true);
                _btnInstall.Text = "Reinstall / Repair";
                if (_opts.LaunchAfterInstall)
                {
                    Close();
                }
            }
            catch (OperationCanceledException)
            {
                _installing = false;
                SetControlsEnabled(true);
                AppendLog("[cancelled] Setup was cancelled cleanly.");
            }
            catch (Exception ex)
            {
                _installing = false;
                SetControlsEnabled(true);
                AppendLog("[error] " + ex.Message);
                MessageBox.Show(this, ex.Message, "Rhythm-ASR Setup Error", MessageBoxButtons.OK, MessageBoxIcon.Error);
            }
        }
    }

    internal static class Program
    {
        [DllImport("kernel32.dll", SetLastError = true)]
        private static extern bool AttachConsole(int dwProcessId);

        private static SetupOptions ParseArgs(string[] args)
        {
            SetupOptions o = new SetupOptions();
            for (int i = 0; i < args.Length; i++)
            {
                string a = args[i];
                if (string.Equals(a, "--headless", StringComparison.OrdinalIgnoreCase))
                {
                    o.Headless = true;
                }
                else if (string.Equals(a, "--print-plan", StringComparison.OrdinalIgnoreCase))
                {
                    o.PrintPlan = true;
                    o.Headless = true;
                }
                else if (string.Equals(a, "--uninstall", StringComparison.OrdinalIgnoreCase))
                {
                    o.Uninstall = true;
                }
                else if (string.Equals(a, "--purge-user-data", StringComparison.OrdinalIgnoreCase))
                {
                    o.PurgeUserData = true;
                }
                else if (string.Equals(a, "--keep-user-data", StringComparison.OrdinalIgnoreCase))
                {
                    o.PurgeUserData = false;
                }
                else if (string.Equals(a, "--no-registry", StringComparison.OrdinalIgnoreCase))
                {
                    o.NoRegistry = true;
                }
                else if (string.Equals(a, "--no-shortcuts", StringComparison.OrdinalIgnoreCase))
                {
                    o.CreateStartMenuShortcut = false;
                    o.CreateDesktopShortcut = false;
                }
                else if (string.Equals(a, "--desktop-shortcut", StringComparison.OrdinalIgnoreCase))
                {
                    o.CreateDesktopShortcut = true;
                }
                else if (string.Equals(a, "--no-launch", StringComparison.OrdinalIgnoreCase))
                {
                    o.LaunchAfterInstall = false;
                }
                else if (string.Equals(a, "--skip-models", StringComparison.OrdinalIgnoreCase))
                {
                    o.SkipModels = true;
                }
                else if (string.Equals(a, "--skip-pip", StringComparison.OrdinalIgnoreCase))
                {
                    o.SkipPip = true;
                }
                else if (string.Equals(a, "--preserve-tier-on-no-gpu", StringComparison.OrdinalIgnoreCase))
                {
                    o.PreserveTierOnNoGpu = true;
                }
                else if (string.Equals(a, "--install-dir", StringComparison.OrdinalIgnoreCase) && i + 1 < args.Length)
                {
                    o.InstallDir = args[++i];
                }
                else if (string.Equals(a, "--tier", StringComparison.OrdinalIgnoreCase) && i + 1 < args.Length)
                {
                    o.Tier = args[++i];
                }
                else if (string.Equals(a, "--ui-mode", StringComparison.OrdinalIgnoreCase) && i + 1 < args.Length)
                {
                    o.UiMode = args[++i];
                }
                else if (string.Equals(a, "--local-zip", StringComparison.OrdinalIgnoreCase) && i + 1 < args.Length)
                {
                    o.LocalZip = args[++i];
                }
                else if (string.Equals(a, "--local-sha256", StringComparison.OrdinalIgnoreCase) && i + 1 < args.Length)
                {
                    o.LocalSha256 = args[++i];
                }
                else if (string.Equals(a, "--python-exe", StringComparison.OrdinalIgnoreCase) && i + 1 < args.Length)
                {
                    o.PythonExe = args[++i];
                }
                else if (string.Equals(a, "--release-api-url", StringComparison.OrdinalIgnoreCase) && i + 1 < args.Length)
                {
                    o.ReleaseApiUrl = args[++i];
                }
            }

            HashSet<string> validTiers = new HashSet<string>(StringComparer.OrdinalIgnoreCase)
            {
                "auto", "best", "fast", "balanced", "eco", "cpu"
            };
            if (!validTiers.Contains(o.Tier))
            {
                throw new ArgumentException("Invalid --tier: " + o.Tier);
            }

            HashSet<string> validUi = new HashSet<string>(StringComparer.OrdinalIgnoreCase)
            {
                "hosted_pwa", "local_web", "native_gui"
            };
            if (!validUi.Contains(o.UiMode))
            {
                throw new ArgumentException("Invalid --ui-mode: " + o.UiMode);
            }
            return o;
        }

        [STAThread]
        public static int Main(string[] args)
        {
            try
            {
                SetupOptions opts = ParseArgs(args);
                if ((opts.Headless || opts.PrintPlan) && !Console.IsOutputRedirected)
                {
                    try { AttachConsole(-1); } catch { }
                }
                HardwareInfo hw = InstallerCore.DetectHardware();

                if (opts.PrintPlan)
                {
                    JavaScriptSerializer ser = new JavaScriptSerializer();
                    Dictionary<string, object> plan = new Dictionary<string, object>();
                    plan["version"] = InstallerCore.InstallerVersion;
                    plan["gpu_name"] = hw.GpuName;
                    plan["vram_mb"] = hw.VramMb;
                    plan["recommended_tier"] = hw.RecommendedTier;
                    plan["default_install_dir"] = opts.InstallDir;
                    Console.WriteLine(ser.Serialize(plan));
                    return 0;
                }

                if (opts.Uninstall)
                {
                    if (!opts.Headless)
                    {
                        Application.EnableVisualStyles();
                        Application.SetCompatibleTextRenderingDefault(false);
                        DialogResult ans = MessageBox.Show(
                            "Keep your personal settings, saved speaker voiceprints, and transcripts folder?\n\n" +
                            "Yes = Keep personal voiceprints & transcripts (recommended)\n" +
                            "No = Delete everything\n" +
                            "Cancel = Abort uninstall",
                            "Uninstall Rhythm-ASR",
                            MessageBoxButtons.YesNoCancel,
                            MessageBoxIcon.Question);
                        if (ans == DialogResult.Cancel)
                        {
                            return 0;
                        }
                        opts.PurgeUserData = (ans == DialogResult.No);
                    }
                    InstallerCore.RunUninstall(opts, delegate(string msg) { Console.WriteLine(msg); });
                    if (!opts.Headless)
                    {
                        MessageBox.Show(
                            opts.PurgeUserData
                                ? "Rhythm-ASR and its local user data were removed."
                                : "Rhythm-ASR was uninstalled. Your saved voiceprints, config, and transcripts were preserved.",
                            "Rhythm-ASR Uninstalled",
                            MessageBoxButtons.OK,
                            MessageBoxIcon.Information);
                    }
                    return 0;
                }

                if (opts.Headless)
                {
                    opts.LaunchAfterInstall = false;
                    InstallerCore.RunInstallAsync(
                        opts,
                        hw,
                        delegate(string msg) { Console.WriteLine(msg); },
                        null,
                        CancellationToken.None).GetAwaiter().GetResult();
                    return 0;
                }

                Application.EnableVisualStyles();
                Application.SetCompatibleTextRenderingDefault(false);
                Application.Run(new SetupWizardForm(opts, hw));
                return 0;
            }
            catch (Exception ex)
            {
                Console.Error.WriteLine("[error] " + ex.Message);
                bool showUiError = true;
                for (int i = 0; i < args.Length; i++)
                {
                    if (string.Equals(args[i], "--headless", StringComparison.OrdinalIgnoreCase) ||
                        string.Equals(args[i], "--print-plan", StringComparison.OrdinalIgnoreCase))
                    {
                        showUiError = false;
                        break;
                    }
                }
                if (showUiError)
                {
                    try
                    {
                        MessageBox.Show(ex.Message, "Rhythm-ASR Setup Error", MessageBoxButtons.OK, MessageBoxIcon.Error);
                    }
                    catch { }
                }
                return 1;
            }
        }
    }
}
