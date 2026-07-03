# NutriRec: Personalized Diet Generation and Recommendation System

## Project Overview
NutriRec is a software framework designed to solve the problem of personalized meal planning. The system bridges the gap between traditional recommendation engines and practical nutritional requirements. By utilizing historical user data and recipe metadata, it generates comprehensive dietary plans that respect both individual taste preferences and strict macro-nutrient constraints.

## Data Source
The system utilizes the public **Food.com (Recipes and Interactions)** dataset from Kaggle. This dataset comprises two primary components:
* **RAW_recipes.csv**: Contains metadata for over 200,000 recipes, including preparation time, tags, ingredients, and detailed nutritional information.
* **RAW_interactions.csv**: Contains over 1.1 million user ratings and reviews, providing the basis for behavioral analysis and personalization.

## Project Objectives
The primary objective is the automated generation of personalized diet plans. The system is designed to:
1.  Predict user preferences based on historical interaction patterns.
2.  Filter recipes based on complex dietary tags (e.g., Vegetarian, Low-Carb).
3.  Optimize daily meal compositions to meet specific caloric and macro-nutrient targets.

## Technical Architecture

### 1. Data Preprocessing and Validation
To ensure model consistency, the system implements a K-Core pruning method, retaining only active users and recipes with a sufficient interaction history. The data is partitioned using a strict chronological split to ensure that the evaluation phase accurately reflects real-world predictive performance without data leakage.

### 2. Hybrid Recommendation Engine
The core recommendation logic is based on a hybrid approach that integrates:
* **Collaborative Filtering**: Analyzing user-item interaction matrices to identify latent behavioral patterns.
* **Content-Based Filtering**: Utilizing recipe metadata (ingredients and tags) to find items similar to a user's historical preferences.
* **Global Popularity**: Incorporating high-performing recipes to ensure reliable suggestions even in high-sparsity scenarios.

### 3. Diet Optimization (Linear Programming)
A significant adaptation in this project is the integration of a mathematical optimization layer. Instead of simply recommending isolated recipes, the system assembles a full daily schedule (Breakfast, Snack, Lunch, Dinner) using **Integer Linear Programming (ILP)**. 

The solver is configured with "Soft Constraints," allowing it to prioritize nutritional balance by minimizing the deviation from protein, fat, and carbohydrate targets while maintaining the required caloric intake.

## Specialized Diet Profiles
The system supports multiple pre-configured dietary regimes, adapted from standard nutritional guidelines:
* **Standard Balanced**: Optimized for general health and balanced macro-nutrient distribution.
* **Low-Carb**: Focused on carbohydrate restriction and healthy fat intake.
* **High-Protein**: Designed for muscle maintenance and increased satiety.
* **Vegetarian**: Strict adherence to plant-based meal selection through tag filtering.

## Installation and Execution

### Requirements
* Python 3.8+
* Dependencies: `pandas`, `numpy`, `scipy`, `implicit`, `sentence-transformers`, `pulp`.

### Setup
1. Clone the repository to your local environment.
2. Ensure the source files from Kaggle (`RAW_recipes.csv` and `RAW_interactions.csv`) are placed in the `data/` directory.
3. Execute the system using:
   ```bash
   python food_model.py