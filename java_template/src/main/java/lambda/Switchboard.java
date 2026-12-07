package lambda;

import com.amazonaws.services.lambda.runtime.Context;
import com.amazonaws.services.lambda.runtime.RequestHandler;
import saaf.Inspector;

import java.awt.image.BufferedImage;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;

public class Switchboard implements RequestHandler<HashMap<String, Object>, HashMap<String, Object>> {

    @Override
    public HashMap<String, Object> handleRequest(HashMap<String, Object> request, Context context) {
        Inspector inspector = new Inspector();
        inspector.inspectAll();

        try {
            String bucket = ImageProcessor.getString(request, "bucket", "");
            String inputKey = ImageProcessor.getString(request, "inputKey", "");
            String outputKey = ImageProcessor.getString(request, "outputKey", "");
            String storageMode = ImageProcessor.getString(request, "storageMode", "s3").toLowerCase();
            boolean useTmp = storageMode.equals("tmp");

            List<String> ops = parseOperations(request);
            if (ops.isEmpty()) {
                throw new IllegalArgumentException("Missing 'operation' or 'operations' in request.");
            }

            // Optional override; defaults to true when writing to output/ or in S3 mode
            boolean uploadFinalToS3 = !useTmp || outputKey.startsWith("output/");
            if (request.containsKey("uploadToS3")) {
                uploadFinalToS3 = Boolean.parseBoolean(request.get("uploadToS3").toString());
            }

            long totalDownloadMs = 0;
            long totalProcessMs = 0;
            long totalUploadMs = 0;
            int cacheHits = 0;

            String currentInputKey = inputKey;
            String ext = ImageProcessor.getFormatFromKey(outputKey);

            for (int i = 0; i < ops.size(); i++) {
                String op = ops.get(i);
                boolean isLast = (i == ops.size() - 1);
                String stepOutputKey = isLast
                        ? outputKey
                        : "in-process/sb_step" + i + "_" + op + "." + ext;

                // 1. Read
                long t0 = System.currentTimeMillis();
                BufferedImage img;
                if (useTmp) {
                    boolean[] hit = new boolean[1];
                    img = ImageProcessor.readFromTmpOrS3(bucket, currentInputKey, hit);
                    if (hit[0]) cacheHits++;
                } else {
                    img = ImageProcessor.downloadFromS3(bucket, currentInputKey);
                }
                long t1 = System.currentTimeMillis();
                totalDownloadMs += (t1 - t0);

                // 2. Process
                BufferedImage result = applyOperation(op, img, request);
                long t2 = System.currentTimeMillis();
                totalProcessMs += (t2 - t1);

                // 3. Write
                if (useTmp) {
                    ImageProcessor.writeToTmp(result, stepOutputKey);
                    if (isLast && uploadFinalToS3) {
                        ImageProcessor.uploadToS3(result, bucket, stepOutputKey);
                    }
                } else {
                    ImageProcessor.uploadToS3(result, bucket, stepOutputKey);
                }
                long t3 = System.currentTimeMillis();
                totalUploadMs += (t3 - t2);

                currentInputKey = stepOutputKey;
            }

            inspector.addAttribute("storageMode", storageMode);
            inspector.addAttribute("operations", String.join(",", ops));
            inspector.addAttribute("inputKey", inputKey);
            inspector.addAttribute("outputKey", outputKey);
            inspector.addAttribute("tmpCacheHits", cacheHits);
            inspector.addAttribute("downloadTimeMs", totalDownloadMs);
            inspector.addAttribute("processTimeMs", totalProcessMs);
            inspector.addAttribute("uploadTimeMs", totalUploadMs);
            inspector.addAttribute("status", "success");
        } catch (Exception e) {
            inspector.addAttribute("status", "error");
            inspector.addAttribute("error", e.getMessage());
        }

        inspector.inspectAllDeltas();
        return inspector.finish();
    }

    private BufferedImage applyOperation(String op, BufferedImage img, HashMap<String, Object> request) {
        switch (op) {
            case "blur":
                int radius = ImageProcessor.getInt(request, "blurRadius", 5);
                return ImageProcessor.gaussianBlur(img, radius);
            case "flip":
                String direction = ImageProcessor.getString(request, "flipDirection", "horizontal");
                return ImageProcessor.flip(img, direction);
            case "resize":
                int width = ImageProcessor.getInt(request, "width", 0);
                int height = ImageProcessor.getInt(request, "height", 0);
                double scale = ImageProcessor.getDouble(request, "scale", 0.5);
                return ImageProcessor.resize(img, width, height, scale);
            default:
                throw new IllegalArgumentException("Unknown operation: " + op);
        }
    }

    private List<String> parseOperations(HashMap<String, Object> request) {
        List<String> ops = new ArrayList<>();
        Object multi = request.get("operations");
        if (multi instanceof List<?>) {
            for (Object item : (List<?>) multi) {
                if (item != null) ops.add(item.toString().trim().toLowerCase());
            }
        } else if (multi instanceof String && !((String) multi).isBlank()) {
            for (String part : ((String) multi).split(",")) {
                if (!part.isBlank()) ops.add(part.trim().toLowerCase());
            }
        } else if (request.get("operation") != null) {
            ops.add(request.get("operation").toString().trim().toLowerCase());
        }
        return ops;
    }
}