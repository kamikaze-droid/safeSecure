// MainWindow.xaml.cs
using System;
using System.Collections.ObjectModel;
using System.IO;
using System.Runtime.InteropServices;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Data;
using System.Windows.Media.Imaging;
using System.Windows.Threading;
using MaterialDesignThemes.Wpf;

// Emgu
using Emgu.CV;
using Emgu.CV.Dnn;
using Emgu.CV.Structure;
using Emgu.CV.Util;
using Emgu.CV.CvEnum;

// LiveCharts
using LiveChartsCore;
using LiveChartsCore.SkiaSharpView;        // ColumnSeries<T>, Axis
using LiveChartsCore.SkiaSharpView.WPF;    // contrôle WPF

// Évite le conflit System.Windows.Size / System.Drawing.Size
using DSize = System.Drawing.Size;

namespace Tranversal   // ⚠️ doit correspondre à x:Class du XAML
{
    public partial class MainWindow : Window
    {
        // ===== Modèle d’alerte =====
        public class DetectionAlert
        {
            public string Message { get; set; } = "";
            public DateTime Time { get; set; }
            public PackIconKind IconKind { get; set; }
            public override string ToString() => $"{Message} - {Time:dd/MM/yyyy HH:mm:ss}";
        }

        // ===== Collections liées à l’UI =====
        public ObservableCollection<DetectionAlert> Alerts { get; } = new();
        public ObservableCollection<BitmapImage> CapturedImages { get; } = new();

        // ===== Stats (LiveCharts) =====
        private readonly ObservableCollection<double> _alertSeries = new();
        private readonly ObservableCollection<string> _xLabels = new();
        private readonly TimeSpan _bucket = TimeSpan.FromSeconds(10);
        private DateTime _chartStart;

        public ISeries[] Series { get; private set; } = Array.Empty<ISeries>();
        public Axis[] XAxes { get; private set; } = Array.Empty<Axis>();
        public Axis[] YAxes { get; private set; } = Array.Empty<Axis>();

        // ===== Caméra / IA =====
        private VideoCapture? _capture;
        private Net? _net;
        private string[]? _labels; // si null → on suppose personIdx = 0
        private DispatcherTimer? _timer;

        // Anti-spam / contrôle
        private DateTime _lastAlertAt = DateTime.MinValue;
        private readonly TimeSpan _alertCooldown = TimeSpan.FromSeconds(3);
        private int _capturedCount = 0;
        private const int MaxCaptures = 50; // sécurité

        // Seuils YOLO
        private const float ObjThresh = 0.40f;    // objectness
        private const float ScoreThresh = 0.45f;  // objectness * prob(classe)

        public MainWindow()
        {
            InitializeComponent();
            DataContext = this;

            // Init graphe
            _chartStart = DateTime.Now;
            Series = new ISeries[]
            {
                new ColumnSeries<double> { Values = _alertSeries, Name = "Alertes / 10s" }
            };
            XAxes = new[] { new Axis { Labels = _xLabels, Name = "Temps" } };
            YAxes = new[] { new Axis { Name = "Alertes" } };

            // Seed initial pour afficher le chart dès le départ
            _alertSeries.Add(0);
            _xLabels.Add(_chartStart.ToString("HH:mm:ss"));
        }

        private void Window_Loaded(object sender, RoutedEventArgs e)
        {
            StartCameraAndAi();
        }

        // ===================== Caméra / IA =====================
        private void StartCameraAndAi()
        {
            try
            {
                _capture = new VideoCapture(0);
                _capture.Set(CapProp.FrameWidth, 1280);
                _capture.Set(CapProp.FrameHeight, 720);
                _capture.Set(CapProp.Fps, 30);
                for (int i = 0; i < 3; i++) _capture.Grab(); // warm-up

                // Chargement YOLO + labels
                var baseDir = AppDomain.CurrentDomain.BaseDirectory;
                var onnxPath = Path.Combine(baseDir, "Resources", "YOLO", "yolov5m-seg.onnx");
                var namesPath = Path.Combine(baseDir, "Resources", "YOLO", "coco.names");

                if (!File.Exists(onnxPath))
                {
                    MessageBox.Show($"Fichier ONNX introuvable:\n{onnxPath}", "YOLO", MessageBoxButton.OK, MessageBoxImage.Warning);
                }
                else
                {
                    _net = DnnInvoke.ReadNetFromONNX(onnxPath);

                    // ⚠️ Certaines versions Emgu n’exposent pas Backend.OpenCV/Target.Cpu :
                    // on laisse les valeurs par défaut (pas d'appel SetPreferableBackend/Target).
                    // Si ta version les expose, tu peux essayer :
                    // _net.SetPreferableBackend(Emgu.CV.Dnn.Backend.OpenCV);
                    // _net.SetPreferableTarget(Emgu.CV.Dnn.Target.Cpu);
                }

                _labels = File.Exists(namesPath)
                    ? Array.ConvertAll(File.ReadAllLines(namesPath), s => s.Trim())
                    : null; // si null → on utilisera personIdx = 0

                _timer = new DispatcherTimer { Interval = TimeSpan.FromMilliseconds(33) }; // ~30 FPS
                _timer.Tick += Timer_Tick;
                _timer.Start();
            }
            catch (Exception ex)
            {
                MessageBox.Show("Erreur caméra/IA : " + ex.Message, "Erreur", MessageBoxButton.OK, MessageBoxImage.Error);
            }
        }

        private void Timer_Tick(object? sender, EventArgs e)
        {
            if (_capture == null) return;

            using (var frame = _capture.QueryFrame())
            {
                if (frame == null || frame.IsEmpty) return;

                // Affichage live
                var live = ToBitmapSource(frame);
                if (live != null) LiveFeed.Source = live;

                // Détection automatique stricte
                if (_net != null && DetectPerson(frame))
                {
                    var now = DateTime.Now;
                    if (now - _lastAlertAt >= _alertCooldown && _capturedCount < MaxCaptures)
                    {
                        var bmp = CaptureImageAndReturnBitmap(frame);
                        if (bmp != null) CapturedImages.Add(bmp);
                        _capturedCount++;

                        AddDetectionAlert("Personne détectée");
                        _lastAlertAt = now;
                    }
                }
            }
        }

        /// <summary>
        /// Retourne true si une "person" est détectée. Compatible sorties 3D [1,rows,85] et 2D [rows,85].
        /// </summary>
        private bool DetectPerson(Mat frame)
        {
            try
            {
                if (_net == null) return false;

                var blob = DnnInvoke.BlobFromImage(
                    frame,
                    1.0f / 255.0f,
                    new DSize(640, 640),               // <-- alias System.Drawing.Size
                    new MCvScalar(0, 0, 0),
                    swapRB: true,
                    crop: false);

                _net.SetInput(blob);

                using var outputs = new VectorOfMat();
                var layerNames = _net.UnconnectedOutLayersNames;
                _net.Forward(outputs, layerNames);
                if (outputs.Size == 0) return false;

                // YOLOv5-seg : [0] détections (1x25200x85) ; [1] protos (masques)
                var det = outputs[0];
                var dataObj = det.GetData();

                // index de classe "person"
                int personIdx = 0; // COCO: person = 0 par défaut
                if (_labels != null)
                {
                    for (int i = 0; i < _labels.Length; i++)
                        if (string.Equals(_labels[i], "person", StringComparison.OrdinalIgnoreCase)) { personIdx = i; break; }
                }

                // Seuils
                const float objThresh = ObjThresh;
                const float scoreThresh = ScoreThresh;

                // Cas 3D: [1, rows, 85]
                if (dataObj is float[,,] d3)
                {
                    int rows = d3.GetLength(1);
                    int fields = d3.GetLength(2);
                    for (int i = 0; i < rows; i++)
                    {
                        float obj = d3[0, i, 4];
                        if (obj < objThresh) continue;

                        int clsCol = 5 + personIdx;
                        if (clsCol >= fields) continue;

                        float p = d3[0, i, clsCol];
                        float score = obj * p;
                        if (score >= scoreThresh) return true;
                    }
                }
                // Cas 2D: [rows, 85]
                else if (dataObj is float[,] d2)
                {
                    int rows = d2.GetLength(0);
                    int fields = d2.GetLength(1);
                    for (int i = 0; i < rows; i++)
                    {
                        float obj = d2[i, 4];
                        if (obj < objThresh) continue;

                        int clsCol = 5 + personIdx;
                        if (clsCol >= fields) continue;

                        float p = d2[i, clsCol];
                        float score = obj * p;
                        if (score >= scoreThresh) return true;
                    }
                }
                else
                {
                    // Format inattendu
                    return false;
                }
            }
            catch
            {
                // ignore / log si besoin
            }
            return false;
        }

        private BitmapImage? CaptureImageAndReturnBitmap(Mat frame)
        {
            try
            {
                string dir = Path.Combine(AppDomain.CurrentDomain.BaseDirectory, "CapturedImages");
                Directory.CreateDirectory(dir);
                string path = Path.Combine(dir, $"{DateTime.Now:yyyyMMdd_HHmmss}.jpg");

                using (var img = frame.ToImage<Bgr, byte>())
                    img.Save(path);

                var bmp = new BitmapImage();
                bmp.BeginInit();
                bmp.UriSource = new Uri(path, UriKind.Absolute);
                bmp.CacheOption = BitmapCacheOption.OnLoad;
                bmp.EndInit();
                bmp.Freeze();
                return bmp;
            }
            catch
            {
                return null;
            }
        }

        private BitmapSource? ToBitmapSource(Mat mat)
        {
            using (var img = mat.ToImage<Bgr, byte>())
            using (var bmp = img.ToBitmap())
            {
                IntPtr hBitmap = bmp.GetHbitmap();
                try
                {
                    var src = System.Windows.Interop.Imaging.CreateBitmapSourceFromHBitmap(
                        hBitmap, IntPtr.Zero, Int32Rect.Empty, BitmapSizeOptions.FromEmptyOptions());
                    src.Freeze();
                    return src;
                }
                finally { DeleteObject(hBitmap); }
            }
        }

        // ===== Stats helpers =====
        private void AddDetectionAlert(string message)
        {
            var now = DateTime.Now;

            Alerts.Add(new DetectionAlert
            {
                Message = message,
                Time = now,
                IconKind = PackIconKind.Alarm
            });

            BumpAlertStat(now);

            if (AlertList.Items.Count > 0)
                AlertList.ScrollIntoView(AlertList.Items[AlertList.Items.Count - 1]);
        }

        private void BumpAlertStat(DateTime now)
        {
            int idx = (int)Math.Floor((now - _chartStart).TotalSeconds / _bucket.TotalSeconds);

            while (_alertSeries.Count <= idx)
            {
                var labelTime = _chartStart + TimeSpan.FromSeconds(_alertSeries.Count * _bucket.TotalSeconds);
                _alertSeries.Add(0);
                _xLabels.Add(labelTime.ToString("HH:mm:ss"));
            }

            _alertSeries[idx] = _alertSeries[idx] + 1;
        }

        [DllImport("gdi32.dll")] private static extern bool DeleteObject(IntPtr hObject);

        protected override void OnClosed(EventArgs e)
        {
            try
            {
                _timer?.Stop();
                _capture?.Dispose();
                _net?.Dispose();
            }
            catch { }
            base.OnClosed(e);
        }
    }
}
