# TCSS 462: Serverless Image Processing Pipeline

Case study comparing **Full Service Isolation** vs. **Switchboard** (S3-backed and `/tmp`-cached) across **x86_64** and **ARM64 (Graviton2)** on AWS Lambda.

## Team
- **Roman Pavlyshyn** — AWS Infrastructure & Deployment Lead
- **Daniel DeMarco** — Image Processing Implementation Lead
- **Caden McCurley** — Performance Testing & Evaluation Lead

## Pipeline & Benchmark Sequence
The pipeline supports variable sequences of three image manipulations (`resize`, `flip`, and `blur`). For standardized benchmarking across all architectures, the fixed execution order is:

**Gaussian Blur → Horizontal/Vertical Flip → Resize**

Running Gaussian blur first on the full-resolution image maximizes CPU load to highlight x86_64 vs. ARM64 compute differences.

## Repository Structure
- `java_template/` — Java 17 + SAAF Maven project (Resize, Flip, Gaussian Blur, Switchboard)
- `testing/` — FaaS Runner experiment configurations (Cold vs. Warm suites)
- `analysis/` — Scripts for statistical analysis (mean, SD, CV, t-test) and 1M-image cost modeling
- `dataset/` — Tiered test image specifications (actual files hosted in Amazon S3)

## AWS Configuration
- **Runtime:** Java 17
- **Memory:** 2048 MB (1+ full vCPU)
- **Timeout:** 60 seconds
- **S3 Layout:** `input/`, `in-process/`, `output/`
- **Deployed Lambdas (8):**
  - **x86_64:** `switchboard-x86`, `resize-x86`, `flip-x86`, `blur-x86`
  - **ARM64:** `switchboard-arm`, `resize-arm`, `flip-arm`, `blur-arm`