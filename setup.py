from pathlib import Path
from setuptools import setup, find_packages

README = Path(__file__).parent / "README.md"

setup(
    name="nowcasting-exports-maroc",
    version="1.0.0",
    description="Nowcasting des exportations marocaines",
    long_description=README.read_text(encoding="utf-8") if README.exists() else "",
    long_description_content_type="text/markdown",
    author="Votre Nom",
    # Expose 'src' as a top-level package to allow imports like 'import src.data'
    packages=find_packages(),
    include_package_data=True,
    python_requires=">=3.10",
    install_requires=[
        "pandas>=1.5.0",
        "numpy>=1.23.0",
        "scikit-learn>=1.2.0",
        "matplotlib>=3.6.0",
        "seaborn>=0.12.0",
        "plotly>=5.11.0",
        "xgboost>=1.7.0",
        "lightgbm>=3.3.0",
        "statsmodels>=0.13.0",
        "prophet>=1.1",
        "tensorflow>=2.11.0",
        "keras>=2.11.0",
        "pyyaml>=6.0",
    ],
)


