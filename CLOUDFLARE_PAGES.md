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
   - Build command: leave blank
   - Build output directory: `/`
   - Root directory: `/public`
5. Select **Save and Deploy**.

The `public` directory contains only the static page, so Cloudflare does not
scan or install the Python backend dependencies. Before pushing page changes,
run `npm run build` from the repository root and include the generated
`public/index.html` in the commit.

## Update the site

Push changes to the GitHub `main` branch. Cloudflare Pages will publish the
static site automatically.

## Live detection limitation

The static page does not request camera access or send frames. Cloudflare Pages
is a static host; it does not run the project's existing Python/PyTorch
inference server. Cloudflare Workers AI has a separate image-classification
model, but it is not the project's facial-expression model. To restore live
detection while keeping the existing model, deploy the Python server to a
compatible container host and connect the page to that service.
