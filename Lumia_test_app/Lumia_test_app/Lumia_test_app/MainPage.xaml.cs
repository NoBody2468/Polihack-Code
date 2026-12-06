using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Runtime.Serialization;
using System.Runtime.Serialization.Json;
using System.Text;
using Windows.Foundation;
using Windows.Graphics.Display;
using Windows.Networking.Connectivity;
using Windows.Networking.Sockets;
using Windows.UI;
using Windows.UI.Core;
using Windows.UI.Xaml;
using Windows.UI.Xaml.Controls;
using Windows.UI.Xaml.Media;
using Windows.UI.Xaml.Shapes;

namespace Lumia_test_app
{
    [DataContract]
    public class Esp32Packet
    {
        [DataMember(Name = "freq")]
        public List<double> Frequencies { get; set; }

        [DataMember(Name = "incidents")]
        public List<IncidentItem> Incidents { get; set; }
    }

    [DataContract]
    public class IncidentItem
    {
        [DataMember(Name = "hour")]
        public int Hour { get; set; }

        [DataMember(Name = "type")]
        public string Type { get; set; }

        [DataMember(Name = "msg")]
        public string Message { get; set; }
    }

    public sealed partial class MainPage : Page
    {
        private const string ListenPort = "5000";
        private StreamSocketListener _listener;

        // Rolling buffer of last 30 frequency points (Hz)
        private readonly List<double> _freqHistory = new List<double>();
        // Hourly incident counts (0..23)
        private readonly int[] _hourlyIncidents = new int[24];
        private readonly Random _rng = new Random();

        public MainPage()
        {
            this.InitializeComponent();

            DisplayInformation.AutoRotationPreferences =
                DisplayOrientations.Landscape | DisplayOrientations.LandscapeFlipped;

            StartTcpServer();
        }

        private async void StartTcpServer()
        {
            try
            {
                _listener = new StreamSocketListener();
                _listener.ConnectionReceived += Listener_ConnectionReceived;
                await _listener.BindServiceNameAsync(ListenPort);

                string ip = GetLocalWiFiIp();
                ConnectionStatusText.Text = $"Wi-Fi IP: {ip}:{ListenPort}";
            }
            catch (Exception ex)
            {
                ConnectionStatusText.Text = $"Socket error: {ex.Message}";
            }
        }

        private string GetLocalWiFiIp()
        {
            foreach (var host in NetworkInformation.GetHostNames())
            {
                if (host.IPInformation != null &&
                    host.Type == Windows.Networking.HostNameType.Ipv4 &&
                    host.IPInformation.NetworkAdapter != null &&
                    host.IPInformation.NetworkAdapter.IanaInterfaceType == 71) // 71 = Wi-Fi
                {
                    return host.CanonicalName;
                }
            }
            return "Unknown IP";
        }

        private async void Listener_ConnectionReceived(
            StreamSocketListener sender,
            StreamSocketListenerConnectionReceivedEventArgs args)
        {
            try
            {
                using (var stream = args.Socket.InputStream.AsStreamForRead())
                using (var reader = new StreamReader(stream, Encoding.UTF8))
                {
                    string line;
                    while ((line = await reader.ReadLineAsync()) != null)
                    {
                        if (!string.IsNullOrWhiteSpace(line))
                        {
                            await Dispatcher.RunAsync(CoreDispatcherPriority.Normal, () =>
                            {
                                ProcessJsonPacket(line);
                            });
                        }
                    }
                }
            }
            catch
            {
                // Client disconnected; listener stays active for next ESP32 packet
            }
        }

        private void ProcessJsonPacket(string json)
        {
            try
            {
                var serializer = new DataContractJsonSerializer(typeof(Esp32Packet));
                using (var ms = new MemoryStream(Encoding.UTF8.GetBytes(json)))
                {
                    var packet = (Esp32Packet)serializer.ReadObject(ms);
                    if (packet == null) return;

                    // 1. Append frequency points (keep latest 30 samples)
                    if (packet.Frequencies != null && packet.Frequencies.Count > 0)
                    {
                        foreach (double f in packet.Frequencies)
                        {
                            _freqHistory.Add(f);
                            if (_freqHistory.Count > 30)
                                _freqHistory.RemoveAt(0);
                        }
                        DrawSolidAreaGraph();
                    }

                    // 2. Process incidents and check for failures
                    if (packet.Incidents != null && packet.Incidents.Count > 0)
                    {
                        var logBuilder = new StringBuilder();
                        IncidentItem failureFound = null;

                        foreach (var inc in packet.Incidents)
                        {
                            if (inc.Hour >= 0 && inc.Hour < 24)
                            {
                                _hourlyIncidents[inc.Hour]++;
                            }

                            string tag = (inc.Type ?? "INFO").ToUpperInvariant();
                            logBuilder.AppendLine($"[{inc.Hour:00}:00] {tag}: {inc.Message}");

                            if (tag == "FAIL" || tag == "FAILURE" || tag == "ERROR")
                            {
                                failureFound = inc;
                            }
                        }

                        IncidentLogText.Text = logBuilder.ToString();
                        Draw24HourBarGraph();

                        if (failureFound != null)
                        {
                            TriggerFailureAlert(failureFound);
                        }
                    }
                }
            }
            catch (Exception ex)
            {
                IncidentLogText.Text = $"JSON parse error:\n{ex.Message}";
            }
        }

        private void TriggerFailureAlert(IncidentItem failure)
        {
            AlertPanelBorder.Background = new SolidColorBrush(Color.FromArgb(255, 75, 18, 22));
            AlertPanelBorder.BorderBrush = new SolidColorBrush(Color.FromArgb(255, 244, 67, 54));
            AlertTitleText.Foreground = new SolidColorBrush(Color.FromArgb(255, 255, 105, 97));
            AlertTitleText.Text = "FAILURE DETECTED!";
            AlertBannerText.Text = $"Hour {failure.Hour:00}:00 - {failure.Message}";
        }

        private void AcknowledgeButton_Click(object sender, RoutedEventArgs e)
        {
            AlertPanelBorder.Background = new SolidColorBrush(Color.FromArgb(255, 26, 43, 30));
            AlertPanelBorder.BorderBrush = new SolidColorBrush(Color.FromArgb(255, 46, 125, 50));
            AlertTitleText.Foreground = new SolidColorBrush(Color.FromArgb(255, 102, 187, 106));
            AlertTitleText.Text = "STATUS: NORMAL";
            AlertBannerText.Text = "Alert acknowledged. Monitoring...";
        }

        private void SimulateButton_Click(object sender, RoutedEventArgs e)
        {
            int hour = _rng.Next(0, 24);
            bool isFailure = _rng.Next(0, 3) == 0; // 1-in-3 chance of failure
            double f1 = Math.Round(49.5 + _rng.NextDouble() * 1.2, 2);
            double f2 = Math.Round(49.5 + _rng.NextDouble() * 1.2, 2);
            double f3 = Math.Round(49.5 + _rng.NextDouble() * 1.2, 2);

            string sampleJson = isFailure
                ? $"{{\"freq\":[{f1},{f2},{f3}],\"incidents\":[{{\"hour\":{hour},\"type\":\"FAIL\",\"msg\":\"Frequency drop fault\"}}]}}"
                : $"{{\"freq\":[{f1},{f2},{f3}],\"incidents\":[{{\"hour\":{hour},\"type\":\"WARN\",\"msg\":\"Minor ripple\"}}]}}";

            ProcessJsonPacket(sampleJson);
        }

        private void AreaGraphCanvas_SizeChanged(object sender, SizeChangedEventArgs e) => DrawSolidAreaGraph();
        private void BarGraphCanvas_SizeChanged(object sender, SizeChangedEventArgs e) => Draw24HourBarGraph();

        private void DrawSolidAreaGraph()
        {
            double width = AreaGraphCanvas.ActualWidth;
            double height = AreaGraphCanvas.ActualHeight;
            if (width <= 0 || height <= 0 || _freqHistory.Count < 2) return;

            foreach (var line in AreaGraphCanvas.Children.OfType<Line>().ToList())
                AreaGraphCanvas.Children.Remove(line);

            for (int i = 1; i <= 2; i++)
            {
                double yGrid = (height / 3.0) * i;
                AreaGraphCanvas.Children.Insert(0, new Line
                {
                    X1 = 0,
                    Y1 = yGrid,
                    X2 = width,
                    Y2 = yGrid,
                    Stroke = new SolidColorBrush(Color.FromArgb(35, 255, 255, 255)),
                    StrokeThickness = 1
                });
            }

            // Auto-scale around min/max frequency (e.g., 48 Hz to 52 Hz)
            double minVal = Math.Floor(_freqHistory.Min() - 0.5);
            double maxVal = Math.Ceiling(_freqHistory.Max() + 0.5);
            if (maxVal - minVal < 1.0) maxVal = minVal + 1.0;

            double stepX = width / (_freqHistory.Count - 1);
            var linePoints = new PointCollection();
            var polygonPoints = new PointCollection { new Point(0, height) };

            for (int i = 0; i < _freqHistory.Count; i++)
            {
                double x = i * stepX;
                double norm = (_freqHistory[i] - minVal) / (maxVal - minVal);
                double y = height - (norm * (height - 8)) - 4;
                var pt = new Point(x, y);
                linePoints.Add(pt);
                polygonPoints.Add(pt);
            }

            polygonPoints.Add(new Point(width, height));
            TopLine.Points = linePoints;
            AreaPolygon.Points = polygonPoints;
            FreqHeaderText.Text = $"Frequency: {_freqHistory.Last():0.00} Hz (Range {minVal:0}-{maxVal:0} Hz)";
        }

        private void Draw24HourBarGraph()
        {
            double width = BarGraphCanvas.ActualWidth;
            double height = BarGraphCanvas.ActualHeight;
            if (width <= 0 || height <= 20) return;

            BarGraphCanvas.Children.Clear();

            double labelAreaHeight = 14.0;
            double chartHeight = height - labelAreaHeight;
            double slotWidth = width / 24.0;
            double barGap = Math.Max(2.0, slotWidth * 0.25);
            double barWidth = Math.Max(2.0, slotWidth - barGap);

            BarGraphCanvas.Children.Add(new Line
            {
                X1 = 0,
                Y1 = chartHeight,
                X2 = width,
                Y2 = chartHeight,
                Stroke = new SolidColorBrush(Color.FromArgb(60, 255, 255, 255)),
                StrokeThickness = 1
            });

            int maxCount = Math.Max(5, _hourlyIncidents.Max());
            var barBrush = new SolidColorBrush(Color.FromArgb(255, 0, 183, 195));
            var labelBrush = new SolidColorBrush(Color.FromArgb(200, 255, 255, 255));

            for (int hour = 0; hour < 24; hour++)
            {
                double norm = (double)_hourlyIncidents[hour] / maxCount;
                double barHeight = _hourlyIncidents[hour] > 0 ? Math.Max(3.0, norm * (chartHeight - 4)) : 1.0;

                var bar = new Rectangle
                {
                    Width = barWidth,
                    Height = barHeight,
                    Fill = barBrush,
                    RadiusX = 2,
                    RadiusY = 2
                };
                Canvas.SetLeft(bar, (hour * slotWidth) + (barGap / 2.0));
                Canvas.SetTop(bar, chartHeight - barHeight);
                BarGraphCanvas.Children.Add(bar);

                var label = new TextBlock
                {
                    Text = hour.ToString("00"),
                    Width = slotWidth,
                    TextAlignment = TextAlignment.Center,
                    FontSize = 8.5,
                    Foreground = labelBrush
                };
                Canvas.SetLeft(label, hour * slotWidth);
                Canvas.SetTop(label, chartHeight + 2);
                BarGraphCanvas.Children.Add(label);
            }
        }
    }
}