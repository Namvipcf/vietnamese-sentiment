from setuptools import setup, find_packages

setup(
    name="vietnamese-sentiment",
    version="0.1.0",
    packages=find_packages(),
    install_requires=[
        "underthesea>=6.8.0",
        "scikit-learn>=1.0.0",
        "gensim>=4.3.0",
        "wordcloud>=1.9.0",
        "matplotlib>=3.6.0",
        "seaborn>=0.12.0",
        "pandas>=1.5.0",
        "numpy>=1.23.0",
        "emoji>=2.0.0",
        "tqdm>=4.64.0",
    ],
    extras_require={
        "dev": ["pytest>=7.0.0", "pytest-cov>=4.0.0"],
    },
)
