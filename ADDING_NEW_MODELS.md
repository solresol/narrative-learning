# Adding New Models to the Experiment

This guide explains how to add new language models to the Narrative Learning experiment.

## Overview

The project uses a PostgreSQL-based workflow to manage experiments. To add a new model, you need to:

1. Update the model routing code
2. Add model metadata to the database schemas
3. Update the environment generator
4. Load the data into PostgreSQL
5. Create and run investigations

## Step 1: Update Model Routing (`llmcall.py`)

Add the new model's API identifier to the appropriate routing lists in `llmcall.py`:

### For OpenAI models:

```python
# Add to OPENAI_MODELS set (line ~37)
OPENAI_MODELS = {
    # ... existing models ...
    "gpt-5.2",           # Add your model here
}

# Add to dispatch_prediction_prompt() (line ~638)
if model in ["gpt-4o", ..., "gpt-5.2"]:  # Add to list
    return openai_prediction(model, prompt, valid_predictions)

# Add to dispatch_reprompt_prompt() (line ~726)
if model in ["gpt-4o", ..., "gpt-5.2"]:  # Add to list
    return openai_reprompt(model, prompting_creation_prompt)
```

### For Anthropic (Claude) models:

```python
# Add to dispatch_prediction_prompt() (line ~636)
if model in ["claude-3-5-haiku-20241022", ..., "claude-opus-4-5-20251101"]:
    return claude_prediction(model, prompt, valid_predictions)

# Add to dispatch_reprompt_prompt() (line ~724)
if model in ["claude-3-5-haiku-20241022", ..., "claude-opus-4-5-20251101"]:
    return claude_reprompt(model, prompting_creation_prompt)
```

### For Google (Gemini) models:

```python
# Add to dispatch_prediction_prompt() (line ~640)
if model in ["gemini-2.0-flash", ..., "gemini-3-flash"]:
    return gemini_prediction(model, prompt, valid_predictions)

# Add to dispatch_reprompt_prompt() (line ~728)
if model in ["gemini-2.0-flash", ..., "gemini-3-flash"]:
    return gemini_reprompt(model, prompting_creation_prompt)
```

## Step 2: Add Model Release Dates (`postgres-schemas/model_release_dates.sql`)

Add the model to the `language_models` table with its release date:

```sql
INSERT INTO language_models(training_model, release_date, ollama_hosted, vendor)
VALUES ('gpt-5.2','2025-12-11',FALSE,'OpenAI')
ON CONFLICT (training_model) DO UPDATE
SET release_date = EXCLUDED.release_date,
    ollama_hosted = EXCLUDED.ollama_hosted,
    vendor = EXCLUDED.vendor;
```

**Fields:**
- `training_model`: API identifier (e.g., "gpt-5.2", "claude-opus-4-5-20251101")
- `release_date`: Model release date in YYYY-MM-DD format
- `ollama_hosted`: TRUE for Ollama models, FALSE for API-hosted models
- `vendor`: Vendor name (e.g., "OpenAI", "Anthropic", "Google DeepMind")

## Step 3: Update Environment Generator (`env_generator.py`)

Add short name mappings for your model in the `model_mapping` dictionary (line ~31):

```python
model_mapping = {
    # ... existing mappings ...

    # Add your models here:
    "openai52": "gpt-5.2",          # 3 examples
    "openai5210": "gpt-5.2",        # 10 examples
    "opus45": "claude-opus-4-5-20251101",
    "opus4510": "claude-opus-4-5-20251101",
    "gemini3flash": "gemini-3-flash",
    "gemini3flash10": "gemini-3-flash",
}
```

**Naming conventions:**
- Base name: short identifier (e.g., "openai52", "opus45", "gemini3flash")
- With "10" suffix: same model but with 10 examples instead of 3

## Step 4: Add Model Definitions (`postgres-schemas/investigations_data.sql`)

Add model entries to the `models` table (after line ~47):

```sql
-- Basic model (3 examples)
INSERT INTO models(model,training_model,inference_model,example_count,patience)
VALUES ('openai52','gpt-5.2','gpt-4o-mini',3,3)
ON CONFLICT DO NOTHING;

-- With 10 examples
INSERT INTO models(model,training_model,inference_model,example_count,patience)
VALUES ('openai5210','gpt-5.2','gpt-4o-mini',10,3)
ON CONFLICT DO NOTHING;
```

**Fields:**
- `model`: Short name from env_generator.py
- `training_model`: Must match an entry in `language_models` table
- `inference_model`: Model used for inference (usually "gpt-4o-mini")
- `example_count`: Number of examples to use (3 or 10)
- `patience`: Number of rounds without improvement before stopping (usually 3)

**Inference model selection:**
- Use `gpt-4o-mini` for most models (cheap, fast)
- Use `gpt-4.1-mini` for Opus models (better quality)
- Use matching model for Ollama models (e.g., `phi4:latest`)

## Step 5: Load Schema Updates into PostgreSQL

Load the updated schemas into your PostgreSQL database:

```bash
# Load model release dates
psql narrative < postgres-schemas/model_release_dates.sql

# Load model definitions
psql narrative < postgres-schemas/investigations_data.sql
```

## Step 6: Create Investigations

You have two options for creating investigations:

### Option A: Add to investigations_data.sql (Recommended)

Add investigation entries for each dataset-model combination:

```sql
-- For each dataset: espionage, potions, southgermancredit, timetravel_insurance, titanic, wisconsin
INSERT INTO investigations(dataset,model,sqlite_database,round_tracking_file,dump_file)
VALUES (
    'titanic',
    'openai52',
    'results/titanic_medical-openai52.sqlite',
    '.round-tracking-file.titanic.openai52',
    'dumps/titanic_medical-openai52.sql'
) ON CONFLICT DO NOTHING;
```

Then reload:
```bash
psql narrative < postgres-schemas/investigations_data.sql
```

### Option B: Manual SQL INSERT

Connect to the database and insert directly:

```bash
psql narrative -c "INSERT INTO investigations(dataset,model) VALUES ('titanic','openai52')"
```

The other fields (sqlite_database, round_tracking_file, dump_file) are optional.

## Step 7: Run Investigations

### Run all pending investigations:

```bash
./run_pending_investigations.sh
```

This script automatically:
- Finds all investigations without inference data
- Skips Ollama-backed models (by default)
- Runs each investigation using `investigate.py`

### Run a specific investigation:

```bash
# Find the investigation ID
psql narrative -c "SELECT id, dataset, model FROM investigations WHERE model='openai52'"

# Run specific investigation
uv run investigate.py <investigation_id>
```

### Monitor progress:

```bash
# List incomplete investigations
uv run find_incomplete_investigations.py

# Check investigation info
uv run investigation_info.py <investigation_id>
```

## Step 8: Generate Results

After investigations complete:

```bash
# Run ensembling
./run_ensembling.sh

# Export website
uv run export_website.py
```

## Quick Reference: File Locations

- **Model routing**: `llmcall.py`
- **Model metadata**: `postgres-schemas/model_release_dates.sql`
- **Model mappings**: `env_generator.py`
- **Model definitions**: `postgres-schemas/investigations_data.sql`
- **Investigation runner**: `investigate.py`
- **Batch runner**: `run_pending_investigations.sh`

## Troubleshooting

### Model not recognized

**Error**: `UnknownModel` exception

**Solution**: Ensure the model is added to the correct routing list in `llmcall.py` (`dispatch_prediction_prompt` and `dispatch_reprompt_prompt`)

### Foreign key constraint violation

**Error**: `training_model violates foreign key constraint`

**Solution**: Ensure the model exists in `language_models` table first (Step 2)

### Investigation already exists

**Error**: Duplicate key violation on investigations

**Solution**: This is normal - the `ON CONFLICT DO NOTHING` clause handles this

### API authentication failures

**Error**: API key not found or invalid

**Solution**: Ensure you have the appropriate API keys:
- OpenAI: `~/.openai.key`
- Anthropic: `~/.anthropic.key`
- Google: `~/.gemini.key`

## Example: Adding GPT-5.2

Here's a complete example of adding GPT-5.2:

```bash
# 1. Edit llmcall.py - add "gpt-5.2" to OPENAI_MODELS and both dispatch functions

# 2. Edit postgres-schemas/model_release_dates.sql
# Add:
# INSERT INTO language_models(training_model, release_date, ollama_hosted, vendor)
# VALUES ('gpt-5.2','2025-12-11',FALSE,'OpenAI')
# ON CONFLICT (training_model) DO UPDATE SET release_date = EXCLUDED.release_date;

# 3. Edit env_generator.py
# Add to model_mapping:
# "openai52": "gpt-5.2",
# "openai5210": "gpt-5.2",

# 4. Edit postgres-schemas/investigations_data.sql
# Add model entries (see Step 4 above)

# 5. Load into database
psql narrative < postgres-schemas/model_release_dates.sql
psql narrative < postgres-schemas/investigations_data.sql

# 6. Optionally add investigations (or let them be created manually later)

# 7. Run experiments
./run_pending_investigations.sh
```

## Notes

- The Makefile is mostly obsolete for the PostgreSQL workflow
- Always test with a single investigation before running all pending investigations
- API costs can be significant - monitor usage carefully
- Some models require specific inference models (check investigations_data.sql for patterns)
