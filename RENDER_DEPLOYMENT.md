# Render Deployment Guide

This guide will help you deploy the IDS Dashboard on Render.

## Prerequisites

1. **GitHub Account**: Push your project to GitHub
2. **Render Account**: Sign up at [render.com](https://render.com)

## Step 1: Prepare Your Project

Your project is now ready for deployment. Confirm these files exist:
- ✅ `Procfile` - Specifies how to run the app
- ✅ `requirements.txt` - Updated with all dependencies
- ✅ `render.yaml` - Render configuration file
- ✅ `build.sh` - Script to download models during build
- ✅ `app.py` - Updated to use PORT environment variable

## Step 2: Push to GitHub

```bash
git add .
git commit -m "Prepare for Render deployment"
git push origin main
```

**Important**: Make sure your `.gitignore` excludes large files:
- `*.pt` (model files)
- `*.mp4` (video files)
- `env/`, `venv/`, etc.

## Step 3: Connect to Render

1. Go to [render.com/dashboard](https://render.com/dashboard)
2. Click **"New +"** → **"Web Service"**
3. Select your GitHub repository
4. Configure the service:
   - **Name**: `ids-dashboard` (or your preferred name)
   - **Environment**: `Python 3.10`
   - **Build Command**: Leave empty (uses Procfile)
   - **Start Command**: `gunicorn app:app`
   - **Plan**: Free (or paid for better performance)

## Step 4: Set Environment Variables (Optional)

In Render Dashboard → Settings → Environment Variables:
```
FLASK_ENV=production
```

## Step 5: Deploy

Click **"Create Web Service"** and Render will:
1. Clone your repository
2. Install dependencies from `requirements.txt`
3. Download YOLO models (handled by build script)
4. Start the service with gunicorn

## Important Notes

### Model Files Handling

The `build.sh` script automatically downloads YOLO models during the build process. This ensures:
- Models are available at runtime
- No need to commit large `.pt` files to GitHub
- Fresh, latest models on each deployment

### Free Plan Limitations

- Services spin down after 15 minutes of inactivity (cold starts take ~30 seconds)
- Limited to 0.5GB RAM
- Upgrade to paid plan if you experience memory issues

### Troubleshooting

**Issue**: Build fails with "No space"
- **Solution**: Use Render's paid tier or optimize model size

**Issue**: Cold start takes too long
- **Solution**: Upgrade to paid plan for consistent running instances

**Issue**: Models not downloading
- **Solution**: Check the build logs in Render Dashboard → "Logs"

**Issue**: Port issues
- **Solution**: Ensure `PORT` environment variable is being used (already fixed in app.py)

## Monitoring

After deployment:
1. Go to your service page on Render
2. Click **"Logs"** to view real-time output
3. Check service health and metrics

## Updating Your Deployment

To deploy changes:
```bash
git push origin main
```

Render will automatically rebuild and redeploy.

## Useful Links

- [Render Docs](https://render.com/docs)
- [Python on Render](https://render.com/docs/deploy-python)
- [YOLO Documentation](https://docs.ultralytics.com/)

---

**Happy deploying! 🚀**
