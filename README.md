# Football Player Performance Profiling using Unsupervised Learning

This project applies machine learning techniques to analyze and categorize professional football players based on their performance metrics from the 2024-2025 season. By using unsupervised learning, the model identifies tactical roles (clusters) that represent how players actually perform on the pitch, regardless of their nominal positions.

## 🚀 Key Features
- **Data Engineering**: Normalized raw statistics per 90 minutes played to ensure fair comparison across the dataset.
- **Unsupervised Learning**: Implemented and compared **K-Means** and **Gaussian Mixture Models (GMM)** for player clustering.
- **Dimensionality Reduction**: Used **PCA (Principal Component Analysis)** to visualize high-dimensional athletic data in 2D space.
- **Model Validation**: Evaluated clustering quality using the **Silhouette Score** and statistical distribution analysis.

## 🛠️ Tech Stack
- **Language**: Python
- **Libraries**: Pandas, NumPy, Scikit-Learn, Matplotlib, Seaborn
- **Environment**: Google Colab / Jupyter Notebook

## 📊 Methodology
1. **Filtering**: Only players with more than 720 minutes played were included to ensure data relevance.
2. **Preprocessing**: Applied `RobustScaler` to handle statistical outliers (e.g., extreme values in defensive vs. offensive metrics).
3. **Clustering**: Divided players into 4 tactical archetypes: Goalkeepers, Defenders, Midfielders, and Forwards.
4. **Analysis**: Created heatmaps to visualize the "Statistical DNA" of each identified cluster.

## 📈 Results
The model successfully mapped players to tactical roles with a Silhouette Score of **0.308**, effectively distinguishing between defensive specialists, playmakers, and goal-scorers based on objective data.
