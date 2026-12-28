# Face and Facial Expression Detection

## Abstract

This project contains a static landing page and Python source for face
detection and facial-expression estimation. The intended inference server
uses OpenCV to locate faces and a pretrained vision transformer to estimate
the expression for each face. Cloudflare Pages can host the static landing
page, but it does not run this Python/PyTorch inference service. The current
Cloudflare Pages deployment is therefore a landing page only; it does not
request webcam access or perform live detection.

## Problem Statement

A static website cannot run the project's Python, OpenCV, and PyTorch model.
Live detection requires a compatible server-side runtime in addition to the
static web page.

## Objectives

- Detect faces from image frames.
- Estimate a facial-expression category and confidence for each detected face.
- Keep the project landing page available as a static Cloudflare Pages site.
- Clearly communicate that live detection is not part of the static deployment.

## Proposed Method

The Python inference source uses OpenCV's Haar cascade to locate faces and the
`trpakov/vit-face-expression` image-classification model to estimate
expressions. A complete hosted version must capture frames in the browser,
send them to a separate Python inference service, and display the annotated
results.

Cloudflare Pages serves the static site from the `public` directory, which
contains only the landing page. No Python source or Python dependencies are
included in the published site.

## Tools and Requirements

- Python
- OpenCV
- PyTorch
- Hugging Face Transformers
- Pillow
- Node.js for the Cloudflare Pages static build
- Cloudflare Pages for the static landing page

## Deployment

Follow [CLOUDFLARE_PAGES.md](./CLOUDFLARE_PAGES.md) to connect the GitHub
repository and configure the Pages site. Run `npm run build` before committing
page changes to update the static `public` copy. The page is static; a
compatible Python backend must be deployed separately for live detection.

## Scope and Limitations

This project demonstrates face detection and expression classification, not
identity recognition. Expression labels are model estimates, not definitive
readings of a person's emotions. The current Cloudflare Pages site does not
run the inference model or access the camera. Model bias, lighting, pose,
occlusion, camera quality, and inference-host performance can affect results.
