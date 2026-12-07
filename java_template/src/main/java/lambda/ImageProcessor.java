package lambda;

import com.amazonaws.services.s3.AmazonS3;
import com.amazonaws.services.s3.AmazonS3ClientBuilder;
import com.amazonaws.services.s3.model.ObjectMetadata;
import com.amazonaws.services.s3.model.S3Object;

import javax.imageio.ImageIO;
import java.awt.Graphics2D;
import java.awt.RenderingHints;
import java.awt.image.BufferedImage;
import java.io.ByteArrayInputStream;
import java.io.ByteArrayOutputStream;
import java.io.File;
import java.io.IOException;
import java.io.InputStream;

public class ImageProcessor {

    // Reused across warm Lambda invocations
    private static final AmazonS3 S3 = AmazonS3ClientBuilder.standard().build();
    private static final String TMP_DIR = "/tmp";

    private ImageProcessor() {}

    // ========================== S3 & /tmp I/O ==========================

    public static BufferedImage downloadFromS3(String bucket, String key) throws IOException {
        try (S3Object s3Object = S3.getObject(bucket, key);
             InputStream is = s3Object.getObjectContent()) {
            BufferedImage img = ImageIO.read(is);
            if (img == null) {
                throw new IOException("Failed to decode image from s3://" + bucket + "/" + key);
            }
            return img;
        }
    }

    public static void uploadToS3(BufferedImage image, String bucket, String key) throws IOException {
        String format = getFormatFromKey(key);
        BufferedImage prepared = prepareForFormat(image, format);

        ByteArrayOutputStream baos = new ByteArrayOutputStream();
        if (!ImageIO.write(prepared, format, baos)) {
            throw new IOException("No ImageIO writer found for format: " + format);
        }

        byte[] bytes = baos.toByteArray();
        ObjectMetadata meta = new ObjectMetadata();
        meta.setContentLength(bytes.length);
        meta.setContentType(format.equals("png") ? "image/png" : "image/jpeg");

        try (InputStream is = new ByteArrayInputStream(bytes)) {
            S3.putObject(bucket, key, is, meta);
        }
    }

    public static BufferedImage readFromTmpOrS3(String bucket, String key, boolean[] cacheHitOut) throws IOException {
        File tmpFile = getTmpFile(key);
        if (tmpFile.exists()) {
            cacheHitOut[0] = true;
            BufferedImage img = ImageIO.read(tmpFile);
            if (img != null) {
                return img;
            }
        }
        cacheHitOut[0] = false;
        BufferedImage img = downloadFromS3(bucket, key);
        writeToTmp(img, key);
        return img;
    }

    public static void writeToTmp(BufferedImage image, String key) throws IOException {
        String format = getFormatFromKey(key);
        BufferedImage prepared = prepareForFormat(image, format);
        File tmpFile = getTmpFile(key);
        if (!ImageIO.write(prepared, format, tmpFile)) {
            throw new IOException("Failed to write image to /tmp: " + tmpFile.getAbsolutePath());
        }
    }

    private static File getTmpFile(String key) {
        String safeName = key.replace("/", "_");
        return new File(TMP_DIR, safeName);
    }

    public static String getFormatFromKey(String key) {
        String lower = key.toLowerCase();
        if (lower.endsWith(".png")) {
            return "png";
        }
        return "jpg";
    }

    private static BufferedImage prepareForFormat(BufferedImage image, String format) {
        if (!format.equals("png") && image.getColorModel().hasAlpha()) {
            BufferedImage rgb = new BufferedImage(image.getWidth(), image.getHeight(), BufferedImage.TYPE_INT_RGB);
            Graphics2D g = rgb.createGraphics();
            g.drawImage(image, 0, 0, null);
            g.dispose();
            return rgb;
        }
        return image;
    }

    // ========================== IMAGE OPERATIONS ==========================

    /**
     * Separable 2D Gaussian Blur (horizontal pass + vertical pass).
     * CPU-intensive pure Java pixel convolution ideal for x86_64 vs ARM64 benchmarking.
     */
    public static BufferedImage gaussianBlur(BufferedImage src, int radius) {
        if (radius <= 0) {
            return src;
        }

        int width = src.getWidth();
        int height = src.getHeight();
        float[] kernel = createGaussianKernel(radius);

        int[] srcPixels = src.getRGB(0, 0, width, height, null, 0, width);
        int[] tempPixels = new int[srcPixels.length];
        int[] dstPixels = new int[srcPixels.length];

        // Horizontal pass
        for (int y = 0; y < height; y++) {
            int rowOffset = y * width;
            for (int x = 0; x < width; x++) {
                float r = 0, g = 0, b = 0, a = 0;
                for (int k = -radius; k <= radius; k++) {
                    int sx = Math.min(Math.max(x + k, 0), width - 1);
                    int pixel = srcPixels[rowOffset + sx];
                    float w = kernel[k + radius];
                    a += ((pixel >>> 24) & 0xFF) * w;
                    r += ((pixel >>> 16) & 0xFF) * w;
                    g += ((pixel >>> 8) & 0xFF) * w;
                    b += (pixel & 0xFF) * w;
                }
                tempPixels[rowOffset + x] = (clamp(a) << 24) | (clamp(r) << 16) | (clamp(g) << 8) | clamp(b);
            }
        }

        // Vertical pass
        for (int y = 0; y < height; y++) {
            int rowOffset = y * width;
            for (int x = 0; x < width; x++) {
                float r = 0, g = 0, b = 0, a = 0;
                for (int k = -radius; k <= radius; k++) {
                    int sy = Math.min(Math.max(y + k, 0), height - 1);
                    int pixel = tempPixels[sy * width + x];
                    float w = kernel[k + radius];
                    a += ((pixel >>> 24) & 0xFF) * w;
                    r += ((pixel >>> 16) & 0xFF) * w;
                    g += ((pixel >>> 8) & 0xFF) * w;
                    b += (pixel & 0xFF) * w;
                }
                dstPixels[rowOffset + x] = (clamp(a) << 24) | (clamp(r) << 16) | (clamp(g) << 8) | clamp(b);
            }
        }

        int imageType = src.getColorModel().hasAlpha() ? BufferedImage.TYPE_INT_ARGB : BufferedImage.TYPE_INT_RGB;
        BufferedImage dst = new BufferedImage(width, height, imageType);
        dst.setRGB(0, 0, width, height, dstPixels, 0, width);
        return dst;
    }

    private static float[] createGaussianKernel(int radius) {
        int size = radius * 2 + 1;
        float[] kernel = new float[size];
        double sigma = Math.max(radius / 2.0, 1.0);
        double twoSigmaSq = 2.0 * sigma * sigma;
        float sum = 0f;

        for (int i = -radius; i <= radius; i++) {
            float val = (float) Math.exp(-(i * i) / twoSigmaSq);
            kernel[i + radius] = val;
            sum += val;
        }
        for (int i = 0; i < size; i++) {
            kernel[i] /= sum;
        }
        return kernel;
    }

    private static int clamp(float val) {
        int v = Math.round(val);
        return Math.min(255, Math.max(0, v));
    }

    /**
     * Flips an image horizontally, vertically, or both.
     */
    public static BufferedImage flip(BufferedImage src, String direction) {
        int w = src.getWidth();
        int h = src.getHeight();
        int imageType = src.getColorModel().hasAlpha() ? BufferedImage.TYPE_INT_ARGB : BufferedImage.TYPE_INT_RGB;
        BufferedImage dst = new BufferedImage(w, h, imageType);

        Graphics2D g = dst.createGraphics();
        String dir = (direction == null) ? "horizontal" : direction.toLowerCase();
        switch (dir) {
            case "vertical":
                g.drawImage(src, 0, h, w, -h, null);
                break;
            case "both":
                g.drawImage(src, w, h, -w, -h, null);
                break;
            case "horizontal":
            default:
                g.drawImage(src, w, 0, -w, h, null);
                break;
        }
        g.dispose();
        return dst;
    }

    /**
     * Resizes an image using bicubic interpolation.
     * If targetWidth/targetHeight are <= 0, falls back to scaling by scaleFactor (default 0.5).
     */
    public static BufferedImage resize(BufferedImage src, int targetWidth, int targetHeight, double scaleFactor) {
        int w = targetWidth;
        int h = targetHeight;

        if (w <= 0 && h <= 0) {
            double s = (scaleFactor > 0) ? scaleFactor : 0.5;
            w = Math.max(1, (int) Math.round(src.getWidth() * s));
            h = Math.max(1, (int) Math.round(src.getHeight() * s));
        } else if (w <= 0) {
            w = Math.max(1, (int) Math.round(src.getWidth() * ((double) h / src.getHeight())));
        } else if (h <= 0) {
            h = Math.max(1, (int) Math.round(src.getHeight() * ((double) w / src.getWidth())));
        }

        int imageType = src.getColorModel().hasAlpha() ? BufferedImage.TYPE_INT_ARGB : BufferedImage.TYPE_INT_RGB;
        BufferedImage dst = new BufferedImage(w, h, imageType);

        Graphics2D g = dst.createGraphics();
        g.setRenderingHint(RenderingHints.KEY_INTERPOLATION, RenderingHints.VALUE_INTERPOLATION_BICUBIC);
        g.setRenderingHint(RenderingHints.KEY_RENDERING, RenderingHints.VALUE_RENDER_QUALITY);
        g.drawImage(src, 0, 0, w, h, null);
        g.dispose();
        return dst;
    }

    // ========================== REQUEST PARSING HELPERS ==========================

    public static int getInt(java.util.Map<String, Object> req, String key, int defaultVal) {
        Object val = req.get(key);
        if (val == null) return defaultVal;
        if (val instanceof Number) return ((Number) val).intValue();
        return Integer.parseInt(val.toString().trim());
    }

    public static double getDouble(java.util.Map<String, Object> req, String key, double defaultVal) {
        Object val = req.get(key);
        if (val == null) return defaultVal;
        if (val instanceof Number) return ((Number) val).doubleValue();
        return Double.parseDouble(val.toString().trim());
    }

    public static String getString(java.util.Map<String, Object> req, String key, String defaultVal) {
        Object val = req.get(key);
        return (val == null) ? defaultVal : val.toString().trim();
    }
}