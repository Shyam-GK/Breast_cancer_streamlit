import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import pickle
import io
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import KFold
from sklearn import metrics

# --------- Model Functions ----------------

def sigmoid(z):
    z = np.clip(z, -500, 500)
    return 1 / (1 + np.exp(-z))


def LogisticRegression(X, y, eta=0.01, epochs=500, tol=1e-5):
    w = np.zeros(X.shape[1] + 1)
    n_samples = X.shape[0]
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    X_scaled = np.c_[np.ones(n_samples), X_scaled]

    loss_history = []
    convergence_epoch = epochs

    for epoch in range(epochs):
        y_pred = sigmoid(np.dot(X_scaled, w))
        loss = -np.mean(y * np.log(y_pred + 1e-10) + (1 - y) * np.log(1 - y_pred + 1e-10))
        loss_history.append(loss)

        # Stochastic gradient ascent
        for i in range(n_samples):
            y_pred_i = sigmoid(np.dot(X_scaled[i], w))
            yi = y.iloc[i] if hasattr(y, 'iloc') else y[i]
            gradient = X_scaled[i] * (yi - y_pred_i)
            w += eta * gradient

        if epoch > 1 and abs(loss_history[-1] - loss_history[-2]) < tol:
            convergence_epoch = epoch
            break

    return w, scaler, loss_history, convergence_epoch


def LogisticPredict(X, w, scaler):
    X_scaled = scaler.transform(X)
    X_scaled = np.c_[np.ones(X.shape[0]), X_scaled]
    return sigmoid(np.dot(X_scaled, w))


def compute_roc_auc(y_true, y_scores):
    fpr, tpr, _ = metrics.roc_curve(y_true, y_scores)
    auc = metrics.auc(fpr, tpr)
    return fpr, tpr, auc


# --------- Data Preparation ----------------

def prepare_dataframe(orgdf):
    df = orgdf.drop(columns=['ID'], errors='ignore')
    df = df.dropna()

    # Label encode any object columns
    cat_cols = df.select_dtypes(include=['object']).columns
    for col in cat_cols:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col])

    X = df.drop(columns=['Class'])
    y = df['Class']
    y = (y == 4).astype(int)
    return X, y


# --------- Streamlit App ----------------

st.set_page_config(page_title='Breast Cancer Classification', layout='wide', page_icon='🏥')

st.title('🏥 Breast Cancer Classification')
st.markdown('### Enhanced Logistic Regression Model with Interactive Training & Evaluation')

# Initialize session state
if 'best_model' not in st.session_state:
    st.session_state['best_model'] = None
if 'X' not in st.session_state:
    st.session_state['X'] = None
if 'y' not in st.session_state:
    st.session_state['y'] = None
if 'training_complete' not in st.session_state:
    st.session_state['training_complete'] = False

# Sidebar
with st.sidebar:
    st.header('⚙ Configuration')
    
    st.subheader('📁 Data Source')
    upload = st.file_uploader('Upload CSV/Data File', type=['csv', 'data', 'txt'])
    
    st.markdown('---')
    st.subheader('🎯 Training Parameters')
    eta_min = st.number_input('Learning Rate (Min)', value=0.01, step=0.01, format='%.2f')
    eta_max = st.number_input('Learning Rate (Max)', value=0.5, step=0.01, format='%.2f')
    eta_step = st.number_input('Learning Rate (Step)', value=0.05, step=0.01, format='%.2f')
    
    epochs = st.number_input('Max Epochs', value=500, step=50, min_value=100)
    tol = st.number_input('Tolerance', value=1e-5, format='%.2e')
    threshold = st.slider('Classification Threshold', 0.0, 1.0, 0.5, 0.01)
    
    st.markdown('---')
    st.info('💡 Upload dataset and train model to enable predictions')

# Main Tabs
tab1, tab2, tab3, tab4 = st.tabs(['📊 Data Explorer', '🎯 Train & Evaluate', '🔮 Predict', '📖 About'])

# ===== TAB 1: Data Explorer =====
with tab1:
    st.header('📊 Dataset Overview')
    
    if upload is not None:
        try:
            # Try to read the file
            orgdf = pd.read_csv(upload, header=None, na_values='?')
            
            # Assign column names if we have 11 columns
            if orgdf.shape[1] == 11:
                orgdf.columns = [
                    'ID', 'Clump_Thickness', 'Uniformity_Cell_Size', 'Uniformity_Cell_Shape',
                    'Marginal_Adhesion', 'Single_Epithelial_Cell_Size', 'Bare_Nuclei',
                    'Bland_Chromatin', 'Normal_Nucleoli', 'Mitoses', 'Class'
                ]
            
            st.success(f'✅ Dataset loaded successfully! Shape: {orgdf.shape}')
            
            # Prepare data
            X, y = prepare_dataframe(orgdf)
            st.session_state['X'] = X
            st.session_state['y'] = y
            st.session_state['orgdf'] = orgdf
            
            # Display tabs for data exploration
            data_tab1, data_tab2, data_tab3 = st.tabs(['Preview', 'Statistics', 'Visualizations'])
            
            with data_tab1:
                st.subheader('Dataset Preview')
                st.dataframe(orgdf.head(20), use_container_width=True)
                
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric('Total Samples', len(orgdf))
                with col2:
                    st.metric('Features', X.shape[1])
                with col3:
                    missing = orgdf.isnull().sum().sum()
                    st.metric('Missing Values', missing)
            
            with data_tab2:
                st.subheader('Descriptive Statistics')
                st.dataframe(orgdf.describe(), use_container_width=True)
                
                st.subheader('Class Distribution')
                class_counts = orgdf['Class'].value_counts()
                col1, col2 = st.columns([2, 1])
                with col1:
                    fig, ax = plt.subplots(figsize=(8, 4))
                    class_counts.plot(kind='bar', ax=ax, color=['#2ecc71', '#e74c3c'])
                    ax.set_xlabel('Class')
                    ax.set_ylabel('Count')
                    ax.set_title('Class Distribution')
                    ax.set_xticklabels(ax.get_xticklabels(), rotation=0)
                    st.pyplot(fig)
                with col2:
                    st.write('*Class Counts:*')
                    for cls, cnt in class_counts.items():
                        st.write(f'Class {cls}: {cnt}')
                    benign = np.sum(y == 0)
                    malignant = np.sum(y == 1)
                    st.write(f'\n*Binary:*')
                    st.write(f'Benign (0): {benign}')
                    st.write(f'Malignant (1): {malignant}')
            
            with data_tab3:
                st.subheader('Feature Correlation Heatmap')
                numeric_df = orgdf.drop(columns=['ID'], errors='ignore').select_dtypes(include=[np.number])
                
                fig, ax = plt.subplots(figsize=(10, 8))
                corr = numeric_df.corr()
                im = ax.imshow(corr, cmap='coolwarm', aspect='auto', vmin=-1, vmax=1)
                
                ax.set_xticks(range(len(corr.columns)))
                ax.set_yticks(range(len(corr.columns)))
                ax.set_xticklabels(corr.columns, rotation=45, ha='right', fontsize=8)
                ax.set_yticklabels(corr.columns, fontsize=8)
                
                # Add colorbar
                cbar = fig.colorbar(im, ax=ax)
                cbar.set_label('Correlation', rotation=270, labelpad=15)
                
                plt.tight_layout()
                st.pyplot(fig)
                
        except Exception as e:
            st.error(f'Error loading data: {str(e)}')
            st.info('Please ensure your file is in the correct format.')
    else:
        st.info('👈 Please upload a dataset using the sidebar to begin.')
        st.markdown('''
        *Expected format:*
        - CSV or data file
        - 11 columns: ID, 9 features, and Class label
        - Missing values marked as '?'
        - Class values: 2 (benign) or 4 (malignant)
        ''')

# ===== TAB 2: Train & Evaluate =====
with tab2:
    st.header('🎯 Model Training & Evaluation')
    
    if st.session_state['X'] is None or st.session_state['y'] is None:
        st.warning('⚠ Please load a dataset in the Data Explorer tab first.')
    else:
        X = st.session_state['X']
        y = st.session_state['y']
        
        st.subheader('5-Fold Cross-Validation with Grid Search')
        st.write(f'Learning rate range: {eta_min} to {eta_max} (step: {eta_step})')
        st.write(f'Max epochs: {epochs}, Tolerance: {tol}')
        
        if st.button('🚀 Start Training', type='primary', use_container_width=True):
            eta_values = np.arange(eta_min, eta_max + 1e-9, eta_step)
            
            if len(eta_values) == 0:
                st.error('Invalid learning rate range. Please check your parameters.')
            else:
                kf = KFold(n_splits=5, shuffle=True, random_state=42)
                
                all_results = []
                all_rocs = []
                all_losses = []
                all_etas = []
                all_convergence = []
                
                best_overall_f1 = -1
                best_overall_model = None
                
                progress_bar = st.progress(0)
                status_text = st.empty()
                
                fold_results = []
                
                for fold_idx, (train_idx, test_idx) in enumerate(kf.split(X), 1):
                    status_text.text(f'Training Fold {fold_idx}/5...')
                    
                    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
                    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
                    
                    best_fold_f1 = -1
                    best_fold_model = None
                    best_fold_meta = None
                    
                    for eta_idx, eta in enumerate(eta_values):
                        w, scaler, loss_hist, conv_epoch = LogisticRegression(
                            X_train, y_train, eta=eta, epochs=int(epochs), tol=tol
                        )
                        
                        y_scores = LogisticPredict(X_test, w, scaler)
                        y_pred = (y_scores >= threshold).astype(int)
                        
                        precision = metrics.precision_score(y_test, y_pred)
                        recall = metrics.recall_score(y_test, y_pred)
                        f1 = metrics.f1_score(y_test, y_pred)
                        
                        fpr, tpr, auc = compute_roc_auc(y_test.values, y_scores)
                        
                        # Update progress
                        progress = ((fold_idx - 1) * len(eta_values) + eta_idx + 1) / (5 * len(eta_values))
                        progress_bar.progress(progress)
                        
                        if f1 > best_fold_f1:
                            best_fold_f1 = f1
                            best_fold_model = (w, scaler)
                            best_fold_meta = {
                                'precision': precision,
                                'recall': recall,
                                'f1': f1,
                                'eta': eta,
                                'conv_epoch': conv_epoch,
                                'loss_hist': loss_hist,
                                'fpr': fpr,
                                'tpr': tpr,
                                'auc': auc
                            }
                    
                    all_results.append(best_fold_meta)
                    all_rocs.append((best_fold_meta['fpr'], best_fold_meta['tpr'], best_fold_meta['auc']))
                    all_etas.append(best_fold_meta['eta'])
                    all_losses.append(best_fold_meta['loss_hist'])
                    all_convergence.append(best_fold_meta['conv_epoch'])
                    
                    fold_results.append({
                        'Fold': fold_idx,
                        'Best Eta': f"{best_fold_meta['eta']:.3f}",
                        'F1 Score': f"{best_fold_meta['f1']:.4f}",
                        'Precision': f"{best_fold_meta['precision']:.4f}",
                        'Recall': f"{best_fold_meta['recall']:.4f}",
                        'AUC': f"{best_fold_meta['auc']:.4f}",
                        'Converged at': best_fold_meta['conv_epoch']
                    })
                    
                    if best_fold_f1 > best_overall_f1:
                        best_overall_f1 = best_fold_f1
                        best_overall_model = best_fold_model
                
                progress_bar.empty()
                status_text.empty()
                
                st.success('✅ Training completed!')
                
                # Save best model
                st.session_state['best_model'] = {
                    'w': best_overall_model[0],
                    'scaler': best_overall_model[1]
                }
                st.session_state['training_complete'] = True
                
                # Display results
                st.subheader('📊 Cross-Validation Results')
                
                # Fold-wise results
                st.dataframe(pd.DataFrame(fold_results), use_container_width=True)
                
                # Average metrics
                avg_precision = np.mean([r['precision'] for r in all_results])
                avg_recall = np.mean([r['recall'] for r in all_results])
                avg_f1 = np.mean([r['f1'] for r in all_results])
                avg_auc = np.mean([r['auc'] for r in all_results])
                
                col1, col2, col3, col4 = st.columns(4)
                col1.metric('Avg Precision', f'{avg_precision:.4f}')
                col2.metric('Avg Recall', f'{avg_recall:.4f}')
                col3.metric('Avg F1 Score', f'{avg_f1:.4f}')
                col4.metric('Avg AUC', f'{avg_auc:.4f}')
                
                st.write(f'*Optimal Learning Rate:* {np.mean(all_etas):.4f}')
                st.write(f'*Average Convergence Epoch:* {np.mean(all_convergence):.1f}')
                
                # Visualizations
                viz_tab1, viz_tab2, viz_tab3 = st.tabs(['ROC Curves', 'Loss History', 'Confusion Matrix'])
                
                with viz_tab1:
                    fig, ax = plt.subplots(figsize=(8, 6))
                    for i, (fpr, tpr, auc) in enumerate(all_rocs, 1):
                        ax.plot(fpr, tpr, label=f'Fold {i} (AUC={auc:.4f})', linewidth=2)
                    ax.plot([0, 1], [0, 1], 'k--', label='Random', linewidth=1)
                    ax.set_xlabel('False Positive Rate', fontsize=12)
                    ax.set_ylabel('True Positive Rate', fontsize=12)
                    ax.set_title('ROC Curves - 5-Fold Cross-Validation', fontsize=14)
                    ax.legend()
                    ax.grid(alpha=0.3)
                    st.pyplot(fig)
                
                with viz_tab2:
                    fig, ax = plt.subplots(figsize=(10, 6))
                    for i, loss in enumerate(all_losses, 1):
                        ax.plot(loss, label=f'Fold {i}', alpha=0.7)
                    ax.set_xlabel('Epoch', fontsize=12)
                    ax.set_ylabel('Loss', fontsize=12)
                    ax.set_title('Training Loss History', fontsize=14)
                    ax.legend()
                    ax.grid(alpha=0.3)
                    st.pyplot(fig)
                
                with viz_tab3:
                    # Confusion matrix on full dataset
                    w, scaler = best_overall_model
                    y_scores_full = LogisticPredict(X, w, scaler)
                    y_pred_full = (y_scores_full >= threshold).astype(int)
                    
                    cm = metrics.confusion_matrix(y.values, y_pred_full)
                    
                    fig, ax = plt.subplots(figsize=(6, 5))
                    im = ax.imshow(cm, cmap='Blues', aspect='auto')
                    
                    ax.set_xticks([0, 1])
                    ax.set_yticks([0, 1])
                    ax.set_xticklabels(['Benign', 'Malignant'])
                    ax.set_yticklabels(['Benign', 'Malignant'])
                    ax.set_xlabel('Predicted', fontsize=12)
                    ax.set_ylabel('Actual', fontsize=12)
                    ax.set_title('Confusion Matrix', fontsize=14)
                    
                    # Add text annotations
                    for i in range(2):
                        for j in range(2):
                            text = ax.text(j, i, cm[i, j], ha='center', va='center',
                                         color='white' if cm[i, j] > cm.max()/2 else 'black',
                                         fontsize=20, fontweight='bold')
                    
                    plt.colorbar(im, ax=ax)
                    st.pyplot(fig)
                    
                    st.write('*Classification Report:*')
                    report = metrics.classification_report(y.values, y_pred_full, 
                                                          target_names=['Benign', 'Malignant'],
                                                          output_dict=True)
                    st.json(report)
                
                # Model download
                st.subheader('💾 Download Model')
                buf = io.BytesIO()
                pickle.dump({'w': best_overall_model[0], 'scaler': best_overall_model[1]}, buf)
                buf.seek(0)
                st.download_button(
                    '📥 Download Trained Model (pickle)',
                    data=buf,
                    file_name='breast_cancer_logistic_model.pkl',
                    mime='application/octet-stream',
                    use_container_width=True
                )

# ===== TAB 3: Predict =====
with tab3:
    st.header('🔮 Single Sample Prediction')
    
    if not st.session_state['training_complete'] or st.session_state['best_model'] is None:
        st.warning('⚠ Please train the model first in the "Train & Evaluate" tab.')
    else:
        w = st.session_state['best_model']['w']
        scaler = st.session_state['best_model']['scaler']
        X = st.session_state['X']
        
        st.subheader('Enter Feature Values')
        st.write('Adjust the sliders or use the default values (dataset means)')
        
        feature_cols = X.columns.tolist()
        user_input = {}
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            for i in range(0, 3):
                if i < len(feature_cols):
                    feat = feature_cols[i]
                    user_input[feat] = st.slider(
                        feat.replace('_', ' '),
                        float(X[feat].min()),
                        float(X[feat].max()),
                        float(X[feat].mean()),
                        key=f'slider_{feat}'
                    )
        
        with col2:
            for i in range(3, 6):
                if i < len(feature_cols):
                    feat = feature_cols[i]
                    user_input[feat] = st.slider(
                        feat.replace('_', ' '),
                        float(X[feat].min()),
                        float(X[feat].max()),
                        float(X[feat].mean()),
                        key=f'slider_{feat}'
                    )
        
        with col3:
            for i in range(6, 9):
                if i < len(feature_cols):
                    feat = feature_cols[i]
                    user_input[feat] = st.slider(
                        feat.replace('_', ' '),
                        float(X[feat].min()),
                        float(X[feat].max()),
                        float(X[feat].mean()),
                        key=f'slider_{feat}'
                    )
        
        if st.button('🔮 Make Prediction', type='primary', use_container_width=True):
            input_df = pd.DataFrame([user_input])
            
            score = LogisticPredict(input_df, w, scaler)[0]
            prediction = int(score >= threshold)
            
            st.markdown('---')
            st.subheader('Prediction Result')
            
            col1, col2 = st.columns(2)
            
            with col1:
                if prediction == 1:
                    st.error('### ⚠ MALIGNANT')
                    st.metric('Probability', f'{score:.2%}')
                else:
                    st.success('### ✅ BENIGN')
                    st.metric('Probability', f'{(1-score):.2%}')
            
            with col2:
                st.write('*Prediction Details:*')
                st.write(f'- Raw Score: {score:.4f}')
                st.write(f'- Threshold: {threshold}')
                st.write(f'- Classification: {"Malignant" if prediction == 1 else "Benign"}')
            
            # Progress bar for probability
            st.write('*Confidence:*')
            st.progress(score)
            
            # Feature contributions
            st.subheader('📊 Feature Contributions')
            st.write('How much each feature contributed to the prediction')
            
            coef = w[1:]
            x_std = (input_df.values - scaler.mean_) / (scaler.scale_ + 1e-12)
            contributions = coef * x_std.flatten()
            
            contrib_df = pd.DataFrame({
                'Feature': feature_cols,
                'Contribution': contributions
            })
            contrib_df = contrib_df.sort_values('Contribution', key=abs, ascending=False)
            
            fig, ax = plt.subplots(figsize=(10, 6))
            colors = ['#e74c3c' if c > 0 else '#2ecc71' for c in contrib_df['Contribution']]
            ax.barh(contrib_df['Feature'], contrib_df['Contribution'], color=colors)
            ax.set_xlabel('Contribution to Prediction', fontsize=12)
            ax.set_title('Feature Contributions (Positive = Towards Malignant)', fontsize=14)
            ax.axvline(x=0, color='black', linestyle='-', linewidth=0.8)
            ax.grid(axis='x', alpha=0.3)
            plt.tight_layout()
            st.pyplot(fig)
            
            st.dataframe(contrib_df.style.format({'Contribution': '{:.4f}'}), use_container_width=True)

# ===== TAB 4: About =====
with tab4:
    st.header('📖 About This Application')
    
    st.markdown('''
    ### Breast Cancer Classification using Logistic Regression
    
    This application implements a *custom Logistic Regression model* from scratch for binary classification 
    of breast tumors as benign or malignant.
    
    #### 🎯 Features:
    
    - *Interactive Data Exploration*: Visualize dataset statistics, class distribution, and feature correlations
    - *Grid Search Cross-Validation*: Automatically find optimal learning rate across 5 folds
    - *Comprehensive Evaluation*: ROC curves, confusion matrix, precision, recall, F1 score
    - *Real-time Predictions*: Make predictions on new samples with feature contribution analysis
    - *Model Export*: Download trained models for deployment
    
    #### 📊 Dataset Features:
    
    The model uses 9 cellular features from the Wisconsin Breast Cancer Database:
    
    1. *Clump Thickness* - Thickness of cell clumps
    2. *Uniformity of Cell Size* - Consistency in cell size
    3. *Uniformity of Cell Shape* - Consistency in cell shape
    4. *Marginal Adhesion* - Cell-to-cell adhesion
    5. *Single Epithelial Cell Size* - Size of individual cells
    6. *Bare Nuclei* - Proportion of bare nuclei visible
    7. *Bland Chromatin* - Texture and appearance of chromatin
    8. *Normal Nucleoli* - Appearance of nucleoli
    9. *Mitoses* - Frequency of cell division
    
    #### 🔧 Algorithm Details:
    
    - *Model*: Binary Logistic Regression
    - *Optimization*: Stochastic Gradient Ascent
    - *Activation*: Sigmoid function
    - *Preprocessing*: Standard scaling (z-score normalization)
    - *Loss Function*: Binary cross-entropy
    - *Early Stopping*: Based on loss convergence tolerance
    
    #### 🚀 Usage Guide:
    
    1. *Load Data*: Upload your dataset (CSV format) in the sidebar
    2. *Explore*: Review data statistics and visualizations in the Data Explorer tab
    3. *Train*: Configure parameters and train the model with cross-validation
    4. *Predict*: Make predictions on new samples using trained model
    5. *Export*: Download the trained model for future use
    
    #### 📦 Deployment:
    
    To run this application locally:
    
    bash
    pip install streamlit scikit-learn pandas numpy matplotlib
    streamlit run app.py
    
    
    #### ⚠ Disclaimer:
    
    This application is for *educational and research purposes only*. It should not be used as a 
    substitute for professional medical diagnosis. Always consult qualified healthcare professionals 
    for medical advice and treatment decisions.
    
    #### 🔗 Resources:
    
    - Dataset: [UCI Machine Learning Repository - Breast Cancer Wisconsin](https://archive.ics.uci.edu/ml/datasets/Breast+Cancer+Wisconsin+(Original))
    - Documentation: [Streamlit Docs](https://docs.streamlit.io)
    - Source Code: Built with custom implementation of Logistic Regression
    
    ---
    
    *Version 2.0* | Built with ❤ using Streamlit
    ''')

# Footer
st.markdown('---')
st.caption('🏥 Breast Cancer Classification | Logistic Regression from Scratch | © 2024')