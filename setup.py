from setuptools import find_packages, setup


setup(
    name="stock-research-lab-v2",
    version="0.1.0",
    description="Auditable stock research, risk, and learning engine for a gated Robinhood workflow.",
    package_dir={"": "src"},
    packages=find_packages(where="src"),
    python_requires=">=3.9",
    install_requires=[
        "numpy>=1.23.5,<1.24",
        "pandas",
    ],
    extras_require={
        "live": [
            "pandas-market-calendars>=4,<5",
            "yfinance",
        ],
        "backtest": ["vectorbt==0.28.2"],
        "analytics": ["quantstats>=0.0.62,<0.1"],
        "research": ["scikit-learn>=1.3,<2"],
        "optimize": ["PyPortfolioOpt==1.5.5"],
        "dev": [
            "pytest",
            "pandas-market-calendars>=4,<5",
            "vectorbt==0.28.2",
            "quantstats>=0.0.62,<0.1",
            "scikit-learn>=1.3,<2",
            "PyPortfolioOpt==1.5.5",
        ],
    },
)
