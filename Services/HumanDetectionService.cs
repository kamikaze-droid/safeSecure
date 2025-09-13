using Emgu.CV;
using Emgu.CV.Dnn;
using Emgu.CV.Structure;
using System;
using System.Drawing;

namespace VotreProjet.Services
{
    public class HumanDetectionService
    {
        private readonly Net _net;

        public HumanDetectionService(string modelConfig, string modelWeights)
        {
            _net = DnnInvoke.ReadNetFromDarknet(modelConfig, modelWeights);
        }

        public void DetectPerson(Mat frame)
        {
            var blob = DnnInvoke.BlobFromImage(frame, 1.0 / 255.0, new Size(416, 416), new MCvScalar(0, 0, 0), true, crop: false);
            _net.SetInput(blob);
            var output = _net.Forward();

            //foreach (var detection in output)
            //{
            //    // Traitez les détections et filtrez pour les personnes
            //}
        }
    }
}
