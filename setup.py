from setuptools import setup, find_packages

with open("README.md", "r", encoding="utf-8") as f:
    long_description = f.read()

setup(
    name="fintune-mistral",
    version="0.1.0",
    author="Pratham Dabas",
    author_email="dabaspratham28@gmail.com",
    description="QLoRA fine-tuning and GRPO-based RLHF alignment of Mistral-7B for financial domain tasks",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/Perzy-codes/FineTune-Mistra7B",
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    python_requires=">=3.10",
    classifiers=[
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "License :: OSI Approved :: MIT License",
        "Operating System :: POSIX :: Linux",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
    ],
)
