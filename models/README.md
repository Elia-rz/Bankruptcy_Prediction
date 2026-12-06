# Fitted models

Running the workflow creates `best_pipeline.joblib` here. It stores the complete fitted model, including its training preprocessing. The generated model is excluded from Git and from the download archive to keep the repository focused on source code, inputs, and recorded results. Recreate it with the README's run command.

The prediction command reuses the stored transformations. Load only model files from a trusted source because joblib uses Python pickle serialization.
