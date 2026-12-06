from sklearn.preprocessing import StandardScaler, MinMaxScaler


def scale_features(df, numerical_features, method):

    if method == "StandardScaler":
        scaler = StandardScaler()

    else:
        scaler = MinMaxScaler()

    df[numerical_features] = scaler.fit_transform(
        df[numerical_features]
    )

    return df, scaler