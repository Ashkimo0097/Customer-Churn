from src.data_processor import load_data, clean_data, feature_engineering
from src.visualization import plot_churn_distribution, plot_interactions, plot_metric_distributions, plot_confusion_matrix, plot_feature_importance
from src.model import preprocess_features, train_and_evaluate, save_model

def main():
    # 1. Load and Clean
    print("Loading data...")
    df = load_data('Telco-Customer-Churn.csv')
    df = clean_data(df)
    
    # 2. Feature Engineering
    print("Engineering features...")
    df = feature_engineering(df)
    
    # 3. Visualization (EDA)
    print("Generating visualizations...")
    plot_churn_distribution(df)
    plot_interactions(df)
    plot_metric_distributions(df)
    
    # 4. Preprocessing & Modeling
    print("Training models...")
    X, y = preprocess_features(df)
    results, _ = train_and_evaluate(X, y)
    
    # 5. Results & Comparison
    for model_name, result in results.items():
        print(f"\n--- {model_name} Results ---")
        print(f"Accuracy:  {result['accuracy']:.4f}")
        print(f"Precision: {result['precision']:.4f}")
        print(f"Recall:    {result['recall']:.4f}")
        print(f"F1-Score:  {result['f1']:.4f}")
        print(f"ROC-AUC:   {result['roc_auc'] if isinstance(result['roc_auc'], str) else f'{result['roc_auc']:.4f}'}")
        
        plot_confusion_matrix(result['cm'], display_labels=["No Churn", "Churn"], title=f'{model_name} Confusion Matrix')
        
        # Feature Importance
        plot_feature_importance(result['model'], X.columns)
        
        # Save Model
        save_model(result['model'], f'{model_name}_model.pkl')

if __name__ == "__main__":
    main()