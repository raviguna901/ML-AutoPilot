import pandas as pd
from sklearn.preprocessing import OneHotEncoder


def encode_categorical(df, categorical_features):

    encoder = OneHotEncoder(
        sparse_output=False,
        handle_unknown="ignore"
    )

    encoded_data = encoder.fit_transform(
        df[categorical_features]
    )

    encoded_df = pd.DataFrame(
        encoded_data,
        columns=encoder.get_feature_names_out(categorical_features),
        index=df.index
    )

    df = df.drop(columns=categorical_features)

    df = pd.concat([df, encoded_df], axis=1)

    return df, encoder