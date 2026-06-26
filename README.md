# Long-Term Investment Advisory & Portfolio Optimization System

An AI-based decision-support system that recommends and optimizes long-term 
investment portfolios. The system models portfolio allocation as an 
optimization problem and uses heuristic search algorithms to find strong 
allocations under budget and risk constraints.

## Features

- Models portfolio allocation as an AI optimization problem driven by investment amount, duration, risk appetite, target return, and sector preferences
- Heuristic stock-scoring engine based on growth, volatility, dividend stability, diversification, and momentum
- Implements and compares Hill Climbing and Simulated Annealing for allocation optimization
- Produces explainable recommendations with human-readable reasoning
- Interactive dashboard with allocation pie charts, sector distribution, and risk-return tradeoff graphs

## Tech Stack

- **Language:** Python
- **Framework:** Streamlit
- **Libraries:** pandas, NumPy, matplotlib
- **Domain:** Artificial Intelligence / Heuristic Search & Optimization

## How It Works

1. The user provides investment amount, duration, risk appetite, target return, and sector preferences.
2. A heuristic scoring engine ranks candidate stocks across multiple factors.
3. Hill Climbing and Simulated Annealing search for an optimal allocation under budget and risk constraints.
4. The system generates an explainable portfolio recommendation with reasoning.
5. Results are visualized through an interactive Streamlit dashboard.

## How to Run

1. Clone this repository:
