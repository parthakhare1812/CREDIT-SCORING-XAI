from sklearn.preprocessing import OrdinalEncoder
from sklearn.model_selection import train_test_split

def preprocess_data(df):
    """
    Encodes categorical features and splits data.
    """
    df = df.copy()
    
    # Separating Feature and Target
    X = df.drop('credit_risk', axis=1)
    y = df['credit_risk']
    
    # Identify Categorical Columns (strings/categories)
    cat_cols = X.select_dtypes(include=['object', 'category']).columns
    
    # We use OrdinalEncoder to turn strings into 0, 1, 2...
    # We store the encoder to reverse-lookup names later if needed
    encoder = OrdinalEncoder()
    X[cat_cols] = encoder.fit_transform(X[cat_cols])
    
    # Split Train/Test
    # stratify=y ensures we have a balanced mix of good/bad loans in both sets
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    return X_train, X_test, y_train, y_test, encoder, list(X.columns)