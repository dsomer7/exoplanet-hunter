import warnings

# lightkurve warns, every time it's imported, about an optional extra (oktopus) we never use
warnings.filterwarnings("ignore", message=".*oktopus")
# lightkurve calls astroquery with the old 'objectname' argument; nothing we can change from here
warnings.filterwarnings("ignore", message=".*objectname.*deprecated")
# We only read public data, so the cloud (boto3) route that astroquery offers is not needed
warnings.filterwarnings("ignore", message=".*cloud dataset access")
