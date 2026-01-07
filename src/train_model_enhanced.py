import pickle
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, roc_curve
from sklearn.metrics import precision_recall_curve, average_precision_score
import matplotlib.pyplot as plt
import seaborn as sns
from preprocessing_enhanced import load_and_preprocess, get_feature_importance
import warnings
warnings.filterwarnings('ignore')

def train_enhanced_model():
    """Train enhanced Random Forest model with hyperparameter tuning"""
    
    print("🚀 Starting enhanced model training...")
    
    # Load and preprocess data
    X, y, encoders, scaler = load_and_preprocess()
    
    if X is None or y is None:
        print("❌ Failed to load data!")
        return None
    
    # Split data
    print("📊 Splitting data...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print(f"Training set: {X_train.shape}")
    print(f"Test set: {X_test.shape}")
    
    # Hyperparameter tuning
    print("🔧 Hyperparameter tuning...")
    
    param_grid = {
        'n_estimators': [100, 200, 300],
        'max_depth': [10, 20, None],
        'min_samples_split': [2, 5, 10],
        'min_samples_leaf': [1, 2, 4],
        'class_weight': ['balanced', 'balanced_subsample']
    }
    
    # Base model
    rf = RandomForestClassifier(random_state=42)
    
    # Grid search with cross-validation
    grid_search = GridSearchCV(
        rf, param_grid, 
        cv=5, 
        scoring='roc_auc',
        n_jobs=-1,
        verbose=1
    )
    
    print("⏳ Training model with grid search...")
    grid_search.fit(X_train, y_train)
    
    # Best model
    best_model = grid_search.best_estimator_
    print(f"✅ Best parameters: {grid_search.best_params_}")
    print(f"🎯 Best CV score: {grid_search.best_score_:.4f}")
    
    # Evaluate model
    print("\n📈 Evaluating model...")
    
    # Predictions
    y_pred = best_model.predict(X_test)
    y_pred_proba = best_model.predict_proba(X_test)[:, 1]
    
    # Metrics
    print("\n📊 Classification Report:")
    print(classification_report(y_test, y_pred))
    
    # ROC AUC
    roc_auc = roc_auc_score(y_test, y_pred_proba)
    print(f"\n🎯 ROC AUC Score: {roc_auc:.4f}")
    
    # Cross-validation scores
    cv_scores = cross_val_score(best_model, X_train, y_train, cv=5, scoring='roc_auc')
    print(f"📊 CV ROC AUC: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")
    
    # Feature importance
    print("\n🔍 Feature Importance:")
    importance_df = get_feature_importance(best_model, X.columns)
    if importance_df is not None:
        print(importance_df.head(10))
    
    # Save model and preprocessing objects
    print("\n💾 Saving model and preprocessing objects...")
    
    # Save model
    with open("churn_model.pkl", "wb") as f:
        pickle.dump(best_model, f)
    
    # Save preprocessing objects
    with open("preprocessing_objects.pkl", "wb") as f:
        pickle.dump({
            'encoders': encoders,
            'scaler': scaler,
            'feature_names': list(X.columns)
        }, f)
    
    # Save model metrics
    metrics = {
        'roc_auc': roc_auc,
        'cv_scores': cv_scores,
        'best_params': grid_search.best_params_,
        'feature_importance': importance_df.to_dict() if importance_df is not None else None
    }
    
    with open("model_metrics.pkl", "wb") as f:
        pickle.dump(metrics, f)
    
    print("✅ Model training completed successfully!")
    print(f"📁 Files saved:")
    print("  - churn_model.pkl")
    print("  - preprocessing_objects.pkl") 
    print("  - model_metrics.pkl")
    
    # Create visualizations
    create_model_visualizations(y_test, y_pred, y_pred_proba, best_model, X.columns)
    
    return best_model, metrics

def create_model_visualizations(y_test, y_pred, y_pred_proba, model, feature_names):
    """Create and save model performance visualizations"""
    
    print("\n📊 Creating visualizations...")
    
    # Set style
    plt.style.use('seaborn-v0_8')
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    # 1. Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[0,0])
    axes[0,0].set_title('Confusion Matrix')
    axes[0,0].set_xlabel('Predicted')
    axes[0,0].set_ylabel('Actual')
    
    # 2. ROC Curve
    fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
    roc_auc = roc_auc_score(y_test, y_pred_proba)
    axes[0,1].plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc:.2f})')
    axes[0,1].plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    axes[0,1].set_xlim([0.0, 1.0])
    axes[0,1].set_ylim([0.0, 1.05])
    axes[0,1].set_xlabel('False Positive Rate')
    axes[0,1].set_ylabel('True Positive Rate')
    axes[0,1].set_title('ROC Curve')
    axes[0,1].legend(loc="lower right")
    
    # 3. Precision-Recall Curve
    precision, recall, _ = precision_recall_curve(y_test, y_pred_proba)
    avg_precision = average_precision_score(y_test, y_pred_proba)
    axes[1,0].plot(recall, precision, color='blue', lw=2, label=f'PR curve (AP = {avg_precision:.2f})')
    axes[1,0].set_xlabel('Recall')
    axes[1,0].set_ylabel('Precision')
    axes[1,0].set_title('Precision-Recall Curve')
    axes[1,0].legend()
    
    # 4. Feature Importance (Top 10)
    if hasattr(model, 'feature_importances_'):
        importance_df = pd.DataFrame({
            'feature': feature_names,
            'importance': model.feature_importances_
        }).sort_values('importance', ascending=False).head(10)
        
        axes[1,1].barh(range(len(importance_df)), importance_df['importance'])
        axes[1,1].set_yticks(range(len(importance_df)))
        axes[1,1].set_yticklabels(importance_df['feature'])
        axes[1,1].set_xlabel('Importance')
        axes[1,1].set_title('Top 10 Feature Importance')
    
    plt.tight_layout()
    plt.savefig('model_performance.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    print("✅ Visualizations saved as 'model_performance.png'")

def load_trained_model():
    """Load trained model and preprocessing objects"""
    try:
        with open("churn_model.pkl", "rb") as f:
            model = pickle.load(f)
        
        with open("preprocessing_objects.pkl", "rb") as f:
            preprocessing = pickle.load(f)
        
        with open("model_metrics.pkl", "rb") as f:
            metrics = pickle.load(f)
        
        return model, preprocessing, metrics
    
    except FileNotFoundError:
        print("❌ Model files not found! Please train the model first.")
        return None, None, None

def predict_churn(customer_data, model=None, preprocessing=None):
    """Predict churn for new customer data"""
    
    if model is None or preprocessing is None:
        model, preprocessing, _ = load_trained_model()
        
        if model is None:
            return None
    
    # Preprocess the data
    # This would need to be adapted based on your specific preprocessing steps
    
    # Make prediction
    prediction = model.predict(customer_data)
    probability = model.predict_proba(customer_data)[:, 1]
    
    return prediction, probability

if __name__ == "__main__":
    # Train the model
    model, metrics = train_enhanced_model()
    
    if model is not None:
        print("\n🎉 Training completed successfully!")
        print(f"🎯 Final ROC AUC: {metrics['roc_auc']:.4f}")
    else:
        print("❌ Training failed!")