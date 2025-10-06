# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This is a Shopify analytics system designed to collect, process, and analyze Shopify store data. The project follows a standard Python data analytics architecture.

## Architecture

### Directory Structure

- **src/analytics/** - Analytics logic, metrics calculations, and reporting functions
- **src/api/** - Shopify API integration and data fetching
- **src/models/** - Data models and schemas for Shopify entities (products, orders, customers, etc.)
- **src/services/** - Business logic and orchestration services
- **src/utils/** - Common utilities and helper functions
- **data/raw/** - Raw data from Shopify API
- **data/processed/** - Cleaned and transformed data
- **data/reports/** - Generated reports and visualizations
- **notebooks/** - Jupyter notebooks for exploratory data analysis
- **tests/** - Test suite
- **config/** - Configuration files

### Data Flow

1. API layer fetches data from Shopify API (src/api)
2. Models define structure and validation (src/models)
3. Services orchestrate data processing and transformations (src/services)
4. Analytics layer performs calculations and generates insights (src/analytics)
5. Utilities provide common functionality across all layers (src/utils)

## Development Commands

This project is in initial setup phase. Common commands will be documented here once dependencies and tooling are configured.
