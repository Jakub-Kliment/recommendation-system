import pandas as pd
import great_expectations as gx
import sys
import os
import logging

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from data_pipeline.load_users import load_users
from data_pipeline.load_items import load_items
from data_pipeline.load_interactions import load_interactions

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("data_quality")

def get_context():
    return gx.get_context()

def get_suite(context, name: str):
    suite_name = f"suite_{name}"
    try:
        return context.suites.get(name=suite_name)
    except Exception:
        return context.suites.add(gx.ExpectationSuite(name=suite_name))

def get_batch_definition(context, name: str):
    ds_name = f"ds_{name}"
    try:
        datasource = context.data_sources.get(name=ds_name)
    except Exception:
        datasource = context.data_sources.add_pandas(name=ds_name)
    
    asset_name = f"asset_{name}"
    try:
        asset = datasource.get_asset(name=asset_name)
    except Exception:
        asset = datasource.add_dataframe_asset(name=asset_name)
        
    bd_name = f"bd_{name}"
    try:
        return asset.get_batch_definition(name=bd_name)
    except Exception:
        return asset.add_batch_definition_whole_dataframe(name=bd_name)

def get_validation_definition(context, name: str, batch_definition, suite):
    vd_name = f"vd_{name}"
    try:
        return context.validation_definitions.get(name=vd_name)
    except Exception:
        return context.validation_definitions.add(
            gx.ValidationDefinition(
                name=vd_name,
                data=batch_definition,
                suite=suite
            )
        )

def validate_users(df: pd.DataFrame):
    logger.info("Validating Users data...")
    context = get_context()
    suite = get_suite(context, "users")
    
    # Add expectations if empty
    if not suite.expectations:
        suite.add_expectation(gx.expectations.ExpectColumnToExist(column="user_id"))
        suite.add_expectation(gx.expectations.ExpectColumnToExist(column="age"))
        suite.add_expectation(gx.expectations.ExpectColumnToExist(column="gender"))
        suite.add_expectation(gx.expectations.ExpectColumnValuesToNotBeNull(column="user_id"))
        suite.add_expectation(gx.expectations.ExpectColumnValuesToBeUnique(column="user_id"))
        suite.add_expectation(gx.expectations.ExpectColumnValuesToBeBetween(column="age", min_value=0, max_value=120))
        suite.add_expectation(gx.expectations.ExpectColumnValuesToBeInSet(column="gender", value_set=["male", "female", "other", "unknown"]))
    
    batch_definition = get_batch_definition(context, "users")
    vd = get_validation_definition(context, "users", batch_definition, suite)
    
    results = vd.run(batch_parameters={"dataframe": df})
    return results.success

def validate_items(df: pd.DataFrame):
    logger.info("Validating Items data...")
    context = get_context()
    suite = get_suite(context, "items")
    
    if not suite.expectations:
        suite.add_expectation(gx.expectations.ExpectColumnToExist(column="item_id"))
        suite.add_expectation(gx.expectations.ExpectColumnToExist(column="category"))
        suite.add_expectation(gx.expectations.ExpectColumnValuesToNotBeNull(column="item_id"))
        suite.add_expectation(gx.expectations.ExpectColumnValuesToBeUnique(column="item_id"))
    
    batch_definition = get_batch_definition(context, "items")
    vd = get_validation_definition(context, "items", batch_definition, suite)
    
    results = vd.run(batch_parameters={"dataframe": df})
    return results.success

def validate_interactions(df: pd.DataFrame):
    logger.info("Validating Interactions data...")
    context = get_context()
    suite = get_suite(context, "interactions")
    
    if not suite.expectations:
        suite.add_expectation(gx.expectations.ExpectColumnToExist(column="user_id"))
        suite.add_expectation(gx.expectations.ExpectColumnToExist(column="item_id"))
        suite.add_expectation(gx.expectations.ExpectColumnToExist(column="interaction_type"))
        suite.add_expectation(gx.expectations.ExpectColumnValuesToBeInSet(column="interaction_type", value_set=[
            'click', 'open', 'read', 'share', 'like', 'comment', 'donate', 'subscribe', 'unsubscribe'
        ]))
    
    batch_definition = get_batch_definition(context, "interactions")
    vd = get_validation_definition(context, "interactions", batch_definition, suite)
    
    results = vd.run(batch_parameters={"dataframe": df})
    return results.success

def run_quality_check():
    logger.info("Starting Data Quality Suite...")
    try:
        users = load_users()
        items = load_items()
        interactions = load_interactions()
        
        u_ok = validate_users(users)
        i_ok = validate_items(items)
        int_ok = validate_interactions(interactions)
        
        if not (u_ok and i_ok and int_ok):
            logger.error("Data Quality check FAILED!")
            return False
        
        logger.info("Data Quality check PASSED.")
        return True
    except Exception as e:
        logger.exception("Error during data quality check")
        return False

if __name__ == "__main__":
    success = run_quality_check()
    if not success:
        sys.exit(1)
