def labels(df):
    return (df.label == "spam").to_numpy(dtype="float32")
