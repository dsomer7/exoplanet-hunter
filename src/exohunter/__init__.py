import warnings

# lightkurve warns, every time it's imported, about an optional extra (oktopus) we never use
warnings.filterwarnings("ignore", message=".*oktopus")