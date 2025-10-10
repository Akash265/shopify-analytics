# Streamlit Cloud Deployment Guide

Complete guide to deploy your Demand Forecasting Dashboard to Streamlit Cloud using GitHub.

---

## 📋 Prerequisites

✅ GitHub account (free)
✅ Git repository with your code
✅ Data files committed to repository
✅ Streamlit app ready (`streamlit_app.py`)

---

## 🚀 Quick Deployment Steps

### Step 1: Prepare Repository

**Files needed for deployment:**
```
shopify-analytics/
├── streamlit_app.py          # Main dashboard file
├── requirements.txt           # Python dependencies
├── .streamlit/
│   ├── config.toml           # Streamlit configuration
│   └── secrets.toml.example  # Secrets template
├── data/processed/           # Forecast data (CSV files)
│   ├── demand_forecasts_30days.csv
│   ├── procurement_recommendations.csv
│   ├── model_metrics.csv
│   └── feature_importance.csv
└── .gitignore               # Exclude secrets
```

**✅ Already created for you!**

### Step 2: Add Data Files to Git

Since we need the CSV data files for the dashboard:

```bash
# Add data files
git add data/processed/demand_forecasts_30days.csv
git add data/processed/procurement_recommendations.csv
git add data/processed/model_metrics.csv
git add data/processed/feature_importance.csv

# Add configuration files
git add .streamlit/config.toml
git add .streamlit/secrets.toml.example
git add requirements_streamlit.txt
git add DEPLOYMENT_GUIDE.md

# Update .gitignore
git add .gitignore

# Commit
git commit -m "Prepare for Streamlit Cloud deployment

- Add Streamlit configuration files
- Include necessary CSV data files for dashboard
- Add deployment guide and requirements
"

# Push to GitHub
git push origin master
```

### Step 3: Sign Up for Streamlit Cloud

1. Go to **[share.streamlit.io](https://share.streamlit.io)**
2. Click **"Sign up"** or **"Sign in with GitHub"**
3. Authorize Streamlit to access your GitHub repositories

### Step 4: Deploy Your App

1. Click **"New app"** button
2. Fill in the deployment form:
   - **Repository:** Select your `shopify-analytics` repository
   - **Branch:** `master` (or `main`)
   - **Main file path:** `streamlit_app.py`
3. Click **"Deploy!"**

**That's it!** Your dashboard will be live in 2-3 minutes.

---

## 📦 Deployment Configuration

### Option 1: Use Minimal Requirements (Recommended for Cloud)

Rename `requirements_streamlit.txt` to `requirements.txt` for faster deployment:

```bash
# Backup full requirements
mv requirements.txt requirements_full.txt

# Use streamlit-only requirements
cp requirements_streamlit.txt requirements.txt

# Commit and push
git add requirements.txt requirements_full.txt
git commit -m "Use minimal requirements for Streamlit Cloud"
git push
```

**Benefits:**
- ✅ Faster deployment (fewer dependencies)
- ✅ Smaller container size
- ✅ Only dashboard dependencies
- ✅ No ML training libraries needed

### Option 2: Keep Full Requirements

If you want all dependencies (for local development):
- Deployment will work but take longer
- Streamlit Cloud will install all packages
- Not necessary since models are pre-trained

---

## 🔒 Managing Secrets (Optional)

If your dashboard needs API keys or secrets:

### Local Development

Create `.streamlit/secrets.toml`:
```toml
# Add your secrets here
[shopify]
SHOP_DOMAIN = "your-store.myshopify.com"
ACCESS_TOKEN = "your_token"
```

**⚠️ Never commit this file!** (already in .gitignore)

### Streamlit Cloud

1. Go to your deployed app settings
2. Click **"⋮"** menu → **"Settings"**
3. Click **"Secrets"** tab
4. Paste your secrets in TOML format:
```toml
[shopify]
SHOP_DOMAIN = "your-store.myshopify.com"
ACCESS_TOKEN = "your_token"
```
5. Click **"Save"**

**Note:** Current dashboard uses CSV files, so secrets are optional.

---

## 🔗 Your Deployed App

Once deployed, you'll get a URL like:
```
https://[your-username]-shopify-analytics-[random].streamlit.app
```

**Features:**
- 🌐 Accessible from anywhere
- 📱 Works on mobile
- 🔄 Auto-updates when you push to GitHub
- 📊 All 5 dashboard pages functional
- 📥 Download buttons working

---

## 🔄 Updating Your Deployed App

### Automatic Updates

Streamlit Cloud auto-deploys when you push to GitHub:

```bash
# Make changes to your dashboard
nano streamlit_app.py

# Commit and push
git add streamlit_app.py
git commit -m "Update dashboard features"
git push

# App will automatically redeploy!
```

### Manual Redeploy

1. Go to [share.streamlit.io](https://share.streamlit.io)
2. Find your app
3. Click **"⋮"** → **"Reboot app"**

### Update Data Files

```bash
# Regenerate forecasts
python train_demand_forecast.py
python generate_procurement_report.py

# Add updated CSV files
git add data/processed/*.csv
git commit -m "Update forecast data"
git push

# App will show new data!
```

---

## 🎨 Customization

### Change App URL

1. Go to app settings
2. Under **"General"**
3. Change **"App URL"** to your preference
4. Example: `my-demand-forecast.streamlit.app`

### Custom Domain (Pro)

Streamlit Cloud Pro allows custom domains:
- `forecast.yourcompany.com`
- Requires Streamlit Cloud Pro subscription

---

## 📊 Resource Limits

### Free Tier Limits:
- **Apps:** 1 public app
- **Resources:** 1 GB RAM, shared CPU
- **Storage:** Limited by Git repo size
- **Bandwidth:** Unlimited visitors

### If You Need More:
- Upgrade to Streamlit Cloud Pro
- Deploy to your own server
- Use Docker container

---

## 🐛 Troubleshooting

### App Won't Deploy

**Check logs:**
1. Go to your app
2. Click **"Manage app"**
3. View **"Logs"** tab

**Common issues:**

**Missing dependencies:**
```
ModuleNotFoundError: No module named 'plotly'
```
→ Solution: Add to `requirements.txt`

**Data files not found:**
```
FileNotFoundError: data/processed/demand_forecasts_30days.csv
```
→ Solution: Ensure files are committed to Git

**Requirements.txt errors:**
```
ERROR: Could not find a version that satisfies...
```
→ Solution: Remove version pins or use compatible versions

### App is Slow

**Solutions:**
- Use `@st.cache_data` decorators (already implemented)
- Reduce data size
- Optimize DataFrame operations
- Use minimal requirements.txt

### App Shows Old Data

**Solution:**
```bash
# Clear cache in Streamlit Cloud
# Click "⋮" → "Clear cache" → "Clear cache"
```

Or add cache clearing button in your app:
```python
if st.button("Clear Cache"):
    st.cache_data.clear()
    st.rerun()
```

---

## 📱 Sharing Your Dashboard

### Public Access

Your app is publicly accessible by default:
- Anyone with URL can view
- No authentication required
- Perfect for demos and portfolios

### Private Access (Pro)

Streamlit Cloud Pro offers:
- Password protection
- Email whitelist
- Google OAuth
- SSO integration

### Share Link

Copy your app URL and share:
```
https://your-app.streamlit.app
```

Add to:
- LinkedIn
- Portfolio
- Resume
- GitHub README

---

## 🎯 Post-Deployment Checklist

After deploying, verify:

- [ ] App loads successfully
- [ ] All 5 pages accessible
- [ ] Metrics display correctly
- [ ] Charts render properly
- [ ] Tables show data
- [ ] Download buttons work
- [ ] Filters function correctly
- [ ] No error messages
- [ ] Mobile view works
- [ ] Data is up-to-date

---

## 💡 Best Practices

### 1. **Regular Updates**
```bash
# Weekly: Update forecasts
python train_demand_forecast.py
git add data/processed/*.csv
git commit -m "Weekly forecast update"
git push
```

### 2. **Monitor Performance**
- Check Streamlit Cloud metrics
- Review app logs regularly
- Monitor error rates

### 3. **Version Control**
```bash
# Tag releases
git tag -a v1.0 -m "Initial deployment"
git push --tags
```

### 4. **Documentation**
- Keep README.md updated
- Document any configuration changes
- Note data refresh schedule

### 5. **Security**
- Never commit secrets
- Use .gitignore properly
- Rotate API keys regularly

---

## 🔧 Advanced Configuration

### Custom Streamlit Config

Edit `.streamlit/config.toml`:

```toml
[theme]
primaryColor = "#FF4B4B"
backgroundColor = "#FFFFFF"
secondaryBackgroundColor = "#F0F2F6"
textColor = "#0E1117"

[server]
maxUploadSize = 200
maxMessageSize = 200
```

### Environment Variables

Set in Streamlit Cloud settings:
- `ENVIRONMENT=production`
- `LOG_LEVEL=INFO`

Access in code:
```python
import os
env = os.getenv('ENVIRONMENT', 'development')
```

---

## 📞 Support

### Streamlit Resources:
- **Docs:** [docs.streamlit.io](https://docs.streamlit.io)
- **Forum:** [discuss.streamlit.io](https://discuss.streamlit.io)
- **Gallery:** [streamlit.io/gallery](https://streamlit.io/gallery)

### Your App:
- **Logs:** Streamlit Cloud dashboard
- **Issues:** GitHub Issues
- **Updates:** Git commit history

---

## 🎉 Success!

Your demand forecasting dashboard is now live and accessible worldwide!

**Next steps:**
1. Share your URL with team
2. Set up weekly data updates
3. Monitor usage and performance
4. Collect user feedback
5. Iterate and improve

---

## 📋 Quick Reference

```bash
# Deploy
git add .
git commit -m "Deploy to Streamlit Cloud"
git push

# Update data
python train_demand_forecast.py
python generate_procurement_report.py
git add data/processed/*.csv
git commit -m "Update forecasts"
git push

# Local testing
streamlit run streamlit_app.py

# Check requirements
pip list | grep streamlit
```

---

**Deployment Guide v1.0**
**Last Updated:** 2025-10-09
**Status:** Production Ready

Your dashboard is ready for the cloud! 🚀☁️
