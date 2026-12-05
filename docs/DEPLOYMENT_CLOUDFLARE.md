# GoDaddy / BigRock Domain + Cloudflare DNS + Deployment Guide

## Honest Architecture Summary
- **Cloudflare Pages / Workers (Free Tier)** only hosts static/JavaScript frontends and lightweight Edge Workers. It **cannot** run Scikit-learn, Pandas, NLTK, PyPDF2, or MLflow natively.
- Therefore, the recommended free/student deployment setup is:
  1. **Run the Dockerized Python app (FastAPI + Streamlit)** on a Python/Docker host such as **Render (Free Web Service)**, **Hugging Face Spaces (Docker SDK)**, or a student VPS.
  2. **Buy your domain** on **GoDaddy** or **BigRock**.
  3. **Add your domain to Cloudflare (Free Plan)** and update your GoDaddy/BigRock **Nameservers** to the two nameservers Cloudflare provides.
  4. **Create a DNS `CNAME` record in Cloudflare**:
     - Type: `CNAME`
     - Name: `@` (root) or `app` (subdomain like `app.yourdomain.com`)
     - Target: your Render / Hugging Face Spaces hostname (e.g., `your-app.onrender.com`)
     - Proxy status: **Proxied (Orange Cloud)** for free SSL + CDN + DDoS protection.

## Optional: Using Cloudflare MCP Plugin Later
Once you install the official **Cloudflare** plugin in Antigravity and authenticate via Plugins Manager (never paste API tokens in chat), you can ask the assistant to inspect your Cloudflare zones and manage DNS records once your domain is active.
