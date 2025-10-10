# Streamlit Dashboard Guide

## 📊 Interactive Demand Forecasting Dashboard

A beautiful, interactive web dashboard built with Streamlit to visualize and explore your demand forecasting results.

---

## 🚀 Quick Start

### Launch the Dashboard

**Option 1: Using the launch script**
```bash
./run_dashboard.sh
```

**Option 2: Direct command**
```bash
streamlit run streamlit_app.py
```

The dashboard will automatically open in your web browser at `http://localhost:8501`

---

## 📱 Dashboard Features

### 1. **📈 Overview Page**

The landing page provides a high-level summary of your forecasting results:

**Key Metrics**
- Total Forecasted Demand (30 days)
- Recommended Order Quantity (with safety stock)
- Number of SKUs forecasted
- Average daily demand

**Visualizations**
- Daily demand trend for next 30 days
- Demand breakdown by fulfillment location
- Top 10 SKUs by forecasted demand
- SKU distribution by demand category (High/Medium/Low)
- Critical SKUs requiring monitoring

**Use Cases**
- Quick executive summary
- Daily operational overview
- Identify immediate priorities

---

### 2. **🎯 Forecasts Page**

Detailed time-series forecasts with interactive exploration:

**Features**
- Multi-SKU selection and comparison
- Interactive time-series charts (hover for details)
- Weekly demand aggregation
- Location filtering
- Downloadable forecast data (CSV)

**Charts**
- Daily forecast time series by SKU
- Weekly demand bars
- Summary statistics table

**Use Cases**
- Detailed demand analysis
- Pattern identification
- Trend monitoring
- Forecast validation

**How to Use**
1. Select location from sidebar (or "All")
2. Choose SKUs to visualize (multiple selection)
3. Explore interactive charts
4. Download data for external analysis

---

### 3. **🛒 Procurement Page**

Actionable procurement recommendations with multiple views:

**Tabs**

**🔥 High Priority**
- Top 20 SKUs by demand
- Ready-to-order quantities
- Downloadable high-priority list

**📊 All SKUs**
- Complete procurement list
- SKU search functionality
- Sortable columns (demand, order qty, urgency)
- Downloadable complete list

**⚠️ Critical Items**
- High demand + high variability SKUs
- Risk assessment visualization
- Scatter plot (demand vs variability)
- Bubble size = total demand

**📈 Analytics**
- Demand distribution histogram
- Safety stock vs demand scatter plot
- Category-based analysis

**Use Cases**
- Weekly procurement planning
- Order placement decisions
- Risk identification
- Budget allocation

**Procurement Workflow**
1. Review High Priority tab
2. Check Critical Items for risks
3. Download procurement list
4. Place orders with suppliers
5. Monitor Analytics for trends

---

### 4. **📊 Model Performance Page**

Model accuracy and feature analysis:

**Metrics**
- Overall MAE, RMSE, MAPE
- Performance by location
- Best and worst performing models

**Visualizations**
- MAE distribution histogram
- Location performance comparison
- Top 10 best models
- Top 10 models needing improvement
- Feature importance rankings

**Feature Importance**
- Top 15 most influential features
- Visual importance scores
- Feature descriptions

**Use Cases**
- Model validation
- Accuracy assessment
- Feature engineering insights
- Identifying improvement opportunities

---

### 5. **⚙️ Settings Page**

Configuration and system information:

**Features**
- Data file status checker
- Last updated timestamps
- File sizes
- Refresh data button
- Quick command reference
- Documentation links

**Available Actions**
- Reload data cache
- View system status
- Access documentation
- Run training commands

---

## 🎨 Interactive Features

### Sidebar Filters

**Location Filter**
- "All" - View all locations
- Specific location - Filter by warehouse

**Date Information**
- Forecast period display
- 30-day window

### Data Download

Available on multiple pages:
- Forecast data (CSV)
- High priority procurement list
- Complete procurement report
- Filtered datasets

### Interactive Charts

**Plotly Features**
- Hover for details
- Zoom and pan
- Click to highlight
- Download chart as PNG
- Reset axes

---

## 📊 Understanding the Visualizations

### Overview Page

**Daily Demand Trend**
- Line chart showing total demand over 30 days
- Helps identify peaks and patterns
- Blue line = forecasted demand

**Demand by Location**
- Bar chart comparing warehouses
- Color intensity = demand level
- Shows distribution across locations

**Top SKUs Chart**
- Horizontal bar chart
- Color gradient = demand level
- Sorted by total demand

**Demand Distribution Pie**
- High (>300 units/month) - Red
- Medium (100-300 units) - Green
- Low (<100 units) - Orange

### Forecasts Page

**Time Series Chart**
- Multi-line chart for selected SKUs
- Each SKU = different color
- X-axis = Date, Y-axis = Demand
- Hover = exact values

**Weekly Aggregation**
- Grouped bar chart
- Easier to see weekly patterns
- Compare SKUs side-by-side

### Procurement Page

**Critical SKUs Scatter Plot**
- X-axis = Average daily demand
- Y-axis = Standard deviation (variability)
- Bubble size = Total 30-day demand
- Color = Demand level
- Upper right = Most critical

**Analytics Charts**
- Histogram = Distribution of demand
- Scatter = Safety stock relationships
- Colors = Demand categories

### Model Performance

**MAE Distribution**
- Histogram of prediction errors
- Red dashed line = Average
- Most models should cluster near average

**Location Performance**
- Bar chart comparing locations
- Green = Better, Red = Worse
- Helps identify problem areas

**Feature Importance**
- Horizontal bars
- Longer bar = More important
- Color intensity = Importance score

---

## 🔧 Customization

### Changing the Theme

Streamlit supports light and dark themes. Change via:
1. Click "⋮" menu (top right)
2. Settings > Theme
3. Choose Light or Dark

### Adjusting Layout

The dashboard automatically adjusts to screen size. For best experience:
- Desktop: Full screen recommended
- Laptop: 1366x768 minimum
- Tablet: Landscape mode

### Data Refresh

**When to Refresh**
- After retraining models
- After generating new forecasts
- Weekly (recommended)

**How to Refresh**
1. Go to Settings page
2. Click "🔄 Reload Data"
3. Or restart the dashboard

---

## 📈 Business Use Cases

### Daily Operations

**Morning Review (5 minutes)**
1. Open Overview page
2. Check key metrics
3. Review Top 10 SKUs
4. Note any alerts

### Weekly Planning (30 minutes)**
1. Forecasts page - Review trends
2. Procurement page - High Priority tab
3. Download procurement list
4. Place orders with suppliers
5. Check Critical Items tab

### Monthly Analysis (1 hour)**
1. Model Performance - Check accuracy
2. Forecasts - Analyze patterns
3. Procurement Analytics - Budget planning
4. Compare actual vs forecasted

### Stakeholder Presentations**
1. Overview - Executive summary
2. Location charts - Warehouse discussion
3. Top SKUs - Inventory focus
4. Critical Items - Risk management

---

## 💡 Tips & Best Practices

### Data Quality

✅ **Do:**
- Retrain models weekly
- Validate forecasts against actuals
- Monitor model performance
- Update warehouse locations

❌ **Don't:**
- Use outdated forecasts (>1 week)
- Ignore critical SKUs warnings
- Skip model retraining
- Overlook poor-performing models

### Navigation

**Keyboard Shortcuts**
- `Ctrl + R` - Refresh page
- `Ctrl + Click` - Open link in new tab
- `Esc` - Close sidebar

**Filter Usage**
- Start with specific location
- Use "All" for overview
- Search SKUs in Procurement page
- Download data for Excel analysis

### Performance

**For Large Datasets**
- Filter by location first
- Select fewer SKUs in Forecasts
- Use search in Procurement
- Download data for offline analysis

**Loading Time**
- First load: 5-10 seconds
- Cached data: Instant
- Chart updates: Real-time

---

## 🐛 Troubleshooting

### Dashboard Won't Start

```bash
# Check Streamlit installation
pip list | grep streamlit

# Reinstall if needed
pip install streamlit --upgrade

# Try running directly
python -m streamlit run streamlit_app.py
```

### Data Not Loading

**Error: "Forecast data not found"**
```bash
# Generate forecasts first
python train_demand_forecast.py
```

**Error: "Procurement data not found"**
```bash
# Generate reports
python generate_procurement_report.py
```

### Charts Not Displaying

**Check Plotly:**
```bash
pip install plotly --upgrade
```

### Port Already in Use

```bash
# Use different port
streamlit run streamlit_app.py --server.port 8502
```

### Slow Performance

1. Reduce number of SKUs displayed
2. Filter by specific location
3. Clear browser cache
4. Restart dashboard

---

## 🔐 Security & Access

### Local Access Only

By default, the dashboard runs on localhost (127.0.0.1) and is only accessible from your computer.

### Network Access

To allow access from other computers:
```bash
streamlit run streamlit_app.py --server.address 0.0.0.0
```

⚠️ **Warning:** Only enable network access on trusted networks.

### Authentication

For production deployment, consider:
- Reverse proxy with authentication
- VPN access
- Streamlit Cloud deployment
- Password protection

---

## 🌐 Deployment Options

### Local Development (Current)
```bash
streamlit run streamlit_app.py
```

### Streamlit Cloud (Free)
1. Push to GitHub
2. Sign up at share.streamlit.io
3. Connect repository
4. Deploy!

### Docker
```dockerfile
FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY . .
CMD ["streamlit", "run", "streamlit_app.py"]
```

### Production Server
```bash
# Use Streamlit with gunicorn
pip install streamlit-server-state
streamlit run streamlit_app.py --server.headless true
```

---

## 📊 Dashboard Pages Summary

| Page | Purpose | Update Frequency | Primary Users |
|------|---------|------------------|---------------|
| 📈 Overview | Executive summary | Daily | Management |
| 🎯 Forecasts | Detailed analysis | Weekly | Analysts |
| 🛒 Procurement | Order planning | Weekly | Procurement team |
| 📊 Performance | Model accuracy | Monthly | Data scientists |
| ⚙️ Settings | Configuration | As needed | Admin |

---

## 🎯 Key Metrics Explained

### Total Forecasted Demand
Sum of all predicted quantities for next 30 days across all SKUs and locations.

### Recommended Order Qty
Forecasted demand + Safety stock (1.5×σ) + Lead time buffer (7 days)

### MAE (Mean Absolute Error)
Average prediction error in units. Lower is better. Example: MAE of 4.5 means predictions are off by ±4.5 units on average.

### RMSE (Root Mean Squared Error)
Similar to MAE but penalizes larger errors more heavily.

### MAPE (Mean Absolute Percentage Error)
Percentage error. Useful for comparing models. 44% MAPE is acceptable for SKU-level forecasting.

### Safety Stock
Buffer inventory to protect against demand variability and stockouts.

### Lead Time Buffer
Additional inventory to cover supplier delivery time.

---

## 🔄 Data Flow

```
Shopify Orders
    ↓
Data Extraction (main.py)
    ↓
Historical Demand
    ↓
Model Training (train_demand_forecast.py)
    ↓
Forecasts Generated
    ↓
Procurement Reports (generate_procurement_report.py)
    ↓
📊 STREAMLIT DASHBOARD 📊
    ↓
Business Decisions
```

---

## 📚 Additional Resources

### Documentation
- [Streamlit Documentation](https://docs.streamlit.io)
- [Plotly Charts Guide](https://plotly.com/python/)
- [DEMAND_FORECASTING_README.md](DEMAND_FORECASTING_README.md)

### Support
- GitHub Issues: Report bugs
- Internal Wiki: Company-specific guides
- Training Videos: (if available)

---

## 🎨 Screenshots & Examples

### Example Workflow

**Monday Morning:**
1. Open dashboard
2. Overview page - Check key metrics
3. Note: Total demand = 18,097 units
4. Procurement page - High Priority tab
5. Download top 20 SKUs list
6. Send to procurement team

**Wednesday:**
1. Forecasts page
2. Select SKU "SSU-004"
3. Notice increasing trend
4. Download forecast data
5. Share with supplier

**Friday:**
1. Model Performance page
2. Check MAE = 4.48 (good)
3. Review feature importance
4. Note: quantity_lag_28 most important
5. Plan next week's data collection

---

## ✨ Pro Tips

1. **Use Filters** - Always filter by location for focused analysis
2. **Download Data** - Export for offline Excel analysis
3. **Check Critical SKUs** - Review weekly to avoid stockouts
4. **Monitor Performance** - Track MAE trends over time
5. **Validate Forecasts** - Compare predictions with actual demand
6. **Share Insights** - Download charts as PNG for presentations
7. **Set Bookmarks** - Save frequently used pages
8. **Weekly Routine** - Establish consistent review schedule
9. **Mobile Access** - Dashboard works on tablets
10. **Keyboard Shortcuts** - Learn shortcuts for faster navigation

---

## 🚀 Next Steps

1. ✅ Launch dashboard: `./run_dashboard.sh`
2. ✅ Explore Overview page
3. ✅ Filter by your main warehouse
4. ✅ Review high priority SKUs
5. ✅ Download procurement list
6. ✅ Share with team
7. ✅ Set up weekly review schedule
8. ✅ Monitor model performance
9. ✅ Validate forecasts vs actuals
10. ✅ Iterate and improve

---

**Dashboard Version:** 1.0
**Last Updated:** 2025-10-08
**Built with:** Streamlit 1.50.0, Plotly 5.20.0

---

*Happy Forecasting! 📊🎯*
