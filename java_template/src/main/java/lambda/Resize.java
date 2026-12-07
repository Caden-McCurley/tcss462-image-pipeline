package lambda;

import com.amazonaws.services.lambda.runtime.Context;
import com.amazonaws.services.lambda.runtime.RequestHandler;
import saaf.Inspector;

import java.awt.image.BufferedImage;
import java.util.HashMap;

public class Resize implements RequestHandler<HashMap<String, Object>, HashMap<String, Object>> {

    @Override
    public HashMap<String, Object> handleRequest(HashMap<String, Object> request, Context context) {
        Inspector inspector = new Inspector();
        inspector.inspectAll();

        try {
            String bucket = ImageProcessor.getString(request, "bucket", "");
            String inputKey = ImageProcessor.getString(request, "inputKey", "");
            String outputKey = ImageProcessor.getString(request, "outputKey", "");
            int width = ImageProcessor.getInt(request, "width", 0);
            int height = ImageProcessor.getInt(request, "height", 0);
            double scale = ImageProcessor.getDouble(request, "scale", 0.5);

            long t0 = System.currentTimeMillis();
            BufferedImage src = ImageProcessor.downloadFromS3(bucket, inputKey);
            long t1 = System.currentTimeMillis();
            BufferedImage resized = ImageProcessor.resize(src, width, height, scale);
            long t2 = System.currentTimeMillis();
            ImageProcessor.uploadToS3(resized, bucket, outputKey);
            long t3 = System.currentTimeMillis();

            inspector.addAttribute("operation", "resize");
            inspector.addAttribute("outputWidth", resized.getWidth());
            inspector.addAttribute("outputHeight", resized.getHeight());
            inspector.addAttribute("inputKey", inputKey);
            inspector.addAttribute("outputKey", outputKey);
            inspector.addAttribute("downloadTimeMs", t1 - t0);
            inspector.addAttribute("processTimeMs", t2 - t1);
            inspector.addAttribute("uploadTimeMs", t3 - t2);
            inspector.addAttribute("status", "success");
        } catch (Exception e) {
            inspector.addAttribute("status", "error");
            inspector.addAttribute("error", e.getMessage());
        }

        inspector.inspectAllDeltas();
        return inspector.finish();
    }
}