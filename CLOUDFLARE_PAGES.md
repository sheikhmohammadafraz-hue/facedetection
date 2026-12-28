# Deploy the static landing page to Cloudflare Pages

This deployment publishes only the static page. Cloudflare Pages will not run
the Python, OpenCV, or PyTorch inference code, so live camera detection will
remain unavailable until a compatible backend is deployed separately.

## Connect the GitHub repository

1. Sign in to the [Cloudflare dashboard](https://dash.cloudflare.com/).
2. Open **Workers & Pages** and choose **Create application** → **Pages** →
   **Connect to Git**.
3. Authorize GitHub if prompted, then select
   `sheikhmohammadafraz-hue/facedetection`.
4. Configure the build:
   - Production branch: `main`
   - Framework preset: **None**
   - Build command: `npm run build`
   - Build output directory: `public`
   - Root directory: `/`
5. Select **Save and Deploy**.

The build script copies only `index.html` into `public`, so Python source and
dependency files are not included in the published site.

## Update the site

Push changes to the GitHub `main` branch. Cloudflare Pages will build and
publish the new static site automatically.

## Live detection limitation

The static page does not request camera access or send frames. Cloudflare Pages
is a static host; it does not run the project's existing Python/PyTorch
inference server. Cloudflare Workers AI has a separate image-classification
model, but it is not the project's facial-expression model. To restore live
detection while keeping the existing model, deploy the Python server to a
compatible container host and connect the page to that service.
