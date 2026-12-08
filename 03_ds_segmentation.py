#!/usr/bin/env python
# Converted from 03_ds_segmentation.ipynb. Run: python 03_ds_segmentation.py

# %%
## Import libraries

"""Best-effort OTLP/HTTP metrics for the CLTV batch pipelines."""

from __future__ import annotations

import atexit
import os
import threading
import time
from collections.abc import Mapping
from urllib.parse import unquote

import requests

try:
    import psutil
except ImportError:  # Keep observability optional if deployment missed the dependency.
    psutil = None


DEFAULT_SERVICE_NAME = "cltv-pipeline"
DEFAULT_ENVIRONMENT = "unknown"  # only used if DEPLOY_ENV is missing from .env
DEFAULT_TIMEOUT_SECONDS = 15
MEMORY_SAMPLE_INTERVAL_SECONDS = 0.1


def _string_attribute(key: str, value: str) -> dict:
    return {"key": key, "value": {"stringValue": value}}


def _parse_otlp_headers(raw_headers: str) -> dict[str, str]:
    """Parse the OpenTelemetry comma-separated, percent-encoded header format."""
    headers: dict[str, str] = {}
    for item in raw_headers.split(","):
        key, separator, value = item.strip().partition("=")
        if not separator or not key:
            raise ValueError("invalid OTEL_EXPORTER_OTLP_METRICS_HEADERS format")
        headers[unquote(key)] = unquote(value)
    return headers


def push_metrics(
    values: Mapping[str, float | int],
    *,
    pipeline: str,
    units: Mapping[str, str] | None = None,
) -> bool:
    """Push one set of run-level metrics without ever failing the pipeline."""
    try:
        endpoint = os.environ["OTEL_EXPORTER_OTLP_METRICS_ENDPOINT"]
        headers = _parse_otlp_headers(
            os.environ["OTEL_EXPORTER_OTLP_METRICS_HEADERS"]
        )
        units = units or {}
        timestamp = str(time.time_ns())
        point_attributes = [_string_attribute("pipeline", pipeline)]

        payload = {
            "resourceMetrics": [
                {
                    "resource": {
                        "attributes": [
                            _string_attribute(
                                "service.name",
                                os.getenv("OTEL_SERVICE_NAME", DEFAULT_SERVICE_NAME),
                            ),
                            _string_attribute(
                                "deployment.environment",
                                os.getenv("DEPLOY_ENV", DEFAULT_ENVIRONMENT),
                            ),
                            _string_attribute("pipeline.name", pipeline),
                        ]
                    },
                    "scopeMetrics": [
                        {
                            "scope": {"name": "cltv"},
                            "metrics": [
                                {
                                    "name": name,
                                    "unit": units.get(name, ""),
                                    "gauge": {
                                        "dataPoints": [
                                            {
                                                "attributes": point_attributes,
                                                "asDouble": float(value),
                                                "timeUnixNano": timestamp,
                                            }
                                        ]
                                    },
                                }
                                for name, value in values.items()
                            ],
                        }
                    ],
                }
            ]
        }

        response = requests.post(
            endpoint,
            json=payload,
            headers=headers,
            timeout=DEFAULT_TIMEOUT_SECONDS,
        )
        response.raise_for_status()
        print(f"Metrics pushed for pipeline={pipeline}")
        return True
    except Exception as exc:
        # Never print headers or the payload: the authorization secret must not
        # appear in logs, and observability must never fail the data pipeline.
        print(f"WARNING: metrics push failed for pipeline={pipeline}: {exc}")
        return False


class _PeakMemorySampler:
    """Sample this notebook process's resident memory and retain the run peak."""

    def __init__(self) -> None:
        self._stop_event = threading.Event()
        self._peak_bytes: int | None = None
        self._process = None
        self._thread = None

        if psutil is None:
            print("WARNING: peak memory sampling unavailable: psutil is not installed")
            return

        try:
            self._process = psutil.Process(os.getpid())
            self._sample()
            self._thread = threading.Thread(
                target=self._run,
                name="cltv-peak-memory-sampler",
                daemon=True,
            )
            self._thread.start()
        except Exception as exc:
            self._process = None
            print(f"WARNING: peak memory sampling unavailable: {exc}")

    def _sample(self) -> None:
        if self._process is None:
            return
        rss_bytes = int(self._process.memory_info().rss)
        if self._peak_bytes is None or rss_bytes > self._peak_bytes:
            self._peak_bytes = rss_bytes

    def _run(self) -> None:
        while not self._stop_event.wait(MEMORY_SAMPLE_INTERVAL_SECONDS):
            try:
                self._sample()
            except Exception:
                # A failed sample must not affect the pipeline. A final sample is
                # attempted by stop(), and the highest prior value is retained.
                pass

    def stop(self) -> int | None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=1)
        try:
            self._sample()
        except Exception:
            pass
        return self._peak_bytes


class PipelineMetrics:
    """Accumulate one pipeline run and push its metrics exactly once."""

    def __init__(self, pipeline: str) -> None:
        self.pipeline = pipeline
        self._started_at = time.perf_counter()
        self._memory_sampler = _PeakMemorySampler()
        self._rows_processed = 0
        self._finished = False
        self._lock = threading.Lock()
        atexit.register(self._finish_failed_at_exit)

    @property
    def rows_processed(self) -> int:
        return self._rows_processed

    def add_rows(self, rows: int) -> None:
        rows = int(rows)
        if rows < 0:
            raise ValueError("rows must not be negative")
        self._rows_processed += rows

    def finish(self, *, success: bool) -> bool:
        """Push status, duration, rows, and last-success time when successful."""
        with self._lock:
            if self._finished:
                return True
            self._finished = True

        try:
            atexit.unregister(self._finish_failed_at_exit)
        except Exception:
            pass

        peak_memory_bytes = self._memory_sampler.stop()
        values: dict[str, float | int] = {
            "cltv_pipeline_status": 1 if success else 0,
            "cltv_pipeline_duration": time.perf_counter() - self._started_at,
            "cltv_pipeline_rows_processed": self._rows_processed,
        }
        if peak_memory_bytes is not None:
            values["cltv_pipeline_peak_memory_bytes"] = peak_memory_bytes
        if success:
            values["cltv_pipeline_last_success_timestamp"] = time.time()

        return push_metrics(
            values,
            pipeline=self.pipeline,
            units={
                "cltv_pipeline_duration": "s",
                "cltv_pipeline_peak_memory_bytes": "By",
                "cltv_pipeline_last_success_timestamp": "s",
            },
        )

    def _finish_failed_at_exit(self) -> None:
        self.finish(success=False)

pipeline_metrics = PipelineMetrics("segmentation")

import csv
import hashlib
import io
import os
import re
import secrets
import time
import warnings
from datetime import datetime, timedelta, date
from dateutil.relativedelta import relativedelta

import pandas as pd
import psycopg2
from psycopg2 import sql
import requests
import clickhouse_connect
import hvac
from hvac.exceptions import InvalidPath
from dotenv import load_dotenv
import jwt

pd.set_option('display.max_columns', None)

warnings.filterwarnings('ignore')

load_dotenv()

# %%
## Reading ClickHouse + Postgres credentials from Vault

VALUE_KEY = "value"

# Everything that differs between dev and prod comes from .env (see .env.example).
def required_env(name):
    value = os.getenv(name, "").strip()
    if not value:
        raise RuntimeError(f"{name} must be set in .env or the job environment")
    return value


DEPLOY_ENV = required_env("DEPLOY_ENV")  # environment label on the metrics, e.g. dev / prod
PG_SCHEMA = required_env("PG_SCHEMA")  # Postgres schema holding tenants, e.g. dev_datatram / prod_datatram
if not PG_SCHEMA.isidentifier():
    raise RuntimeError(f"PG_SCHEMA must be a plain schema name, got {PG_SCHEMA!r}")


def secret_name(name):
    """Normalise a config key to its Vault path (underscores -> hyphens)."""
    return name.replace('_', '-')


def get_secret(vault, mount, name):
    """Read a secret. Raises KeyError if it does not exist."""
    path = secret_name(name)
    try:
        resp = vault.secrets.kv.v2.read_secret_version(
            path=path,
            mount_point=mount,
            raise_on_deleted_version=True,
        )
    except InvalidPath:
        raise KeyError(f"secret not found: {path}")
    return resp['data']['data'][VALUE_KEY]


vault = hvac.Client(url=os.environ['VAULT_ADDR'])
vault.auth.approle.login(
    role_id=os.environ['VAULT_ROLE_ID'],
    secret_id=os.environ['VAULT_SECRET_ID'],
)
vault_mount = os.getenv('VAULT_KV_MOUNT', 'datatram').strip('/')

# ClickHouse credentials (secret names kept their original "ssh-" prefix in Vault)
CH_HOST = get_secret(vault, vault_mount, 'datatram-ssh-host')
CH_USERNAME = get_secret(vault, vault_mount, 'datatram-ssh-username')
CH_PASSWORD = get_secret(vault, vault_mount, 'datatram-ssh-password')
CH_PORT = 8123  # default HTTP port

# Postgres credentials
db_name = get_secret(vault, vault_mount, 'datatram-postgresql-db-name')
db_host = get_secret(vault, vault_mount, 'datatram-postgresql-host')
db_password = get_secret(vault, vault_mount, 'datatram-postgresql-password')
db_port = get_secret(vault, vault_mount, 'datatram-postgresql-port')
db_schema = get_secret(vault, vault_mount, 'datatram-postgresql-schema')
db_user = get_secret(vault, vault_mount, 'datatram-postgresql-user')


def get_clickhouse_client(database):
    """ClickHouse client for a given tenant database, using the credentials above."""
    return clickhouse_connect.get_client(
        host=CH_HOST,
        port=CH_PORT,
        username=CH_USERNAME,
        password=CH_PASSWORD,
        database=database,
    )

# %%
## List of tenants with a connected commerce source (Shopify or BlinkCo)

# The commerce sources these pipelines read orders and customers from
# (data_sources.source_id -> name). A tenant can connect many sources; only these count.
COMMERCE_SOURCES = {1: 'shopify', 8: 'blinkco'}

# --- Establish connection ---
conn = psycopg2.connect(
    host=db_host,
    port=int(db_port),
    dbname=db_name,
    user=db_user,
    password=db_password,
    options=f'-c search_path={db_schema}'
)

# --- Query ---
query = f'''
SELECT
    t.tenant_id,
    REPLACE(t.tenant_name, ' ', '_') || '_' || t.tenant_id AS schema_name,
    tp.source_id,
    -- the source's own time zone first, then the tenant's
    COALESCE(NULLIF(tp.timezone_name, ''), NULLIF(t.timezone, '')) AS timezone
FROM "{PG_SCHEMA}".tenants t
JOIN "{PG_SCHEMA}".tenant_properties tp
    ON tp.tenant_id = t.tenant_id
WHERE tp.source_id IN ({', '.join(str(s) for s in COMMERCE_SOURCES)})
  AND tp.source_connection_status = 'connected';
'''

tenants = pd.read_sql_query(query, conn)

conn.close()

# tenant_properties can hold duplicate rows (seen in prod)
tenants = tenants.drop_duplicates(['schema_name', 'source_id'])
# {schema_name: 'shopify' | 'blinkco'}; a tenant with both gets e.g. 'blinkco+shopify'
# and is failed in the main loop until its two customer bases can be merged.
TENANT_SOURCE = {db: '+'.join(sorted(COMMERCE_SOURCES[s] for s in ids))
                 for db, ids in tenants.groupby('schema_name', sort=False)['source_id']}
tenants = list(TENANT_SOURCE)

print(f"Found {len(tenants)} tenants with a connected commerce source.")
print(TENANT_SOURCE)

# %%
## BlinkCo source: one cleaned order table, built in memory

import re

# A BlinkCo order carries no customer id, so a customer is identified by the
# phone number on the order. blinkco_order_list_transformed has one row per
# order LINE with the order's fields (total, status, ...) repeated on every
# line: order-level values are taken once per order, never summed over lines.
BLINKCO_ORDERS = 'blinkco_order_list_transformed'
BLINKCO_CARTS = 'blinkco_abandoned_carts_transformed'
BLINKCO_MENU = 'blinkco_menu_transformed'
BLINKCO_PLACEHOLDER_EMAIL = '@blinkco.io'  # filled in by BlinkCo when the customer gives no email
BLINKCO_TEST_REASON = 'test order'         # reject_reason of test orders (compared in lower case)
BLINKCO_REQUIRED_COLS = ['order_id', 'customer_name', 'customer_phone', 'status', 'reject_reason',
                         'order_time', 'total', 'item_id', 'item_quantity', 'inserted_at']
BLINKCO_OPTIONAL_COLS = ['customer_email', 'total_discount_amount', 'promo_discount', 'channel']
BLINKCO_ORDER_LEVEL = ['order_id', 'customer_id', 'customer_name', 'phone', 'email',
                       'order_time', 'status', 'total', 'discount', 'channel']
BLINKCO_EMAIL_RE = r'^[^@\s]+@[^@\s]+\.[^@\s]+$'


def blinko_phone_id(phone):
    """Customer id from a phone number: its digits as an integer, so it fits the
    UInt64 id columns. Local Pakistani formats (03..., 3...) become 92... so a
    number always gets the same id. None if there aren't 7-15 digits."""
    digits = re.sub(r'\D', '', '' if phone is None else str(phone))
    if digits.startswith('00'):
        digits = digits[2:]
    if len(digits) == 11 and digits.startswith('03'):
        digits = '92' + digits[1:]
    elif len(digits) == 10 and digits.startswith('3'):
        digits = '92' + digits
    return int(digits) if 7 <= len(digits) <= 15 else None


def blinko_naive_utc(values):
    """Timestamps as tz-naive UTC (ClickHouse stores UTC)."""
    ts = pd.to_datetime(values)
    return ts.dt.tz_convert('UTC').dt.tz_localize(None) if ts.dt.tz is not None else ts


def build_blinko_table(client):
    """The tenant's BlinkCo orders as one cleaned table: one row per order line,
    with the order-level columns repeated (an order with no line keeps one row
    with no item).
    - Each order as of its latest load: order fields come from its most recent
      row. BlinkCo leaves rows from earlier loads current (closed_at NULL), with
      no item and an old status, so those are dropped.
    - Test orders are dropped, and so are orders without a usable phone.
    - customer_id = blinko_phone_id(phone); phone = '+' + those digits.
    - email = the real email on the order; BlinkCo placeholders are blanked.
    - order_time is tz-naive UTC; status is upper case (DELIVERED, REJECTED, ...).
    - discount = total_discount_amount, else promo_discount; channel = sales channel."""
    have = set(client.query_df(f"""
        SELECT name FROM system.columns
        WHERE database = currentDatabase() AND table = '{BLINKCO_ORDERS}'
    """).get('name', []))
    missing = [c for c in BLINKCO_REQUIRED_COLS if c not in have]
    if missing:
        raise ValueError(f"{BLINKCO_ORDERS} is missing required columns: {missing}")
    cols = BLINKCO_REQUIRED_COLS + [c for c in BLINKCO_OPTIONAL_COLS if c in have]
    rows = client.query_df(f"SELECT {', '.join(cols)} FROM {BLINKCO_ORDERS} WHERE closed_at IS NULL")
    if not len(rows.columns):
        rows = pd.DataFrame(columns=cols)
    for c in BLINKCO_OPTIONAL_COLS:
        if c not in rows.columns:
            rows[c] = None
    rows = rows.sort_values('inserted_at', kind='stable')

    # Order level: the most recent row of each order
    orders = rows.groupby('order_id', sort=False).tail(1).copy()
    orders['status'] = orders['status'].fillna('').astype(str).str.strip().str.upper()
    is_test = orders['reject_reason'].fillna('').astype(str).str.strip().str.lower() == BLINKCO_TEST_REASON
    orders['customer_id'] = orders['customer_phone'].map(blinko_phone_id)
    orders = orders[~is_test & orders['customer_id'].notna()].copy()
    orders['customer_id'] = orders['customer_id'].astype('int64')
    orders['phone'] = '+' + orders['customer_id'].astype(str)
    email = orders['customer_email'].fillna('').astype(str).str.strip().str.lower()
    real_email = email.str.match(BLINKCO_EMAIL_RE) & ~email.str.endswith(BLINKCO_PLACEHOLDER_EMAIL)
    orders['email'] = email.where(real_email, '')
    orders['order_time'] = blinko_naive_utc(orders['order_time'])
    orders['total'] = pd.to_numeric(orders['total'], errors='coerce').fillna(0.0).astype(float)
    orders['discount'] = (pd.to_numeric(orders['total_discount_amount'], errors='coerce')
                          .fillna(pd.to_numeric(orders['promo_discount'], errors='coerce'))
                          .fillna(0.0).astype(float))
    orders['channel'] = orders['channel'].fillna('unknown').astype(str)
    orders = orders[BLINKCO_ORDER_LEVEL]

    # Line level: rows that carry an item, one per (order, item), latest kept
    item = rows['item_id'].fillna('').astype(str).str.strip()
    lines = (rows[item != ''].assign(item_id=item[item != ''])
             .drop_duplicates(['order_id', 'item_id'], keep='last')
             [['order_id', 'item_id', 'item_quantity']])

    table = orders.merge(lines, on='order_id', how='left')
    table['order_id'] = pd.to_numeric(table['order_id'], errors='coerce').astype('int64')
    table['item_id'] = pd.to_numeric(table['item_id'], errors='coerce')
    table['item_quantity'] = pd.to_numeric(table['item_quantity'], errors='coerce').fillna(0).astype(int)
    return table.reset_index(drop=True)


def blinko_orders(table):
    """One row per order, with the order-level columns of `build_blinko_table`."""
    return table.drop_duplicates('order_id')[BLINKCO_ORDER_LEVEL].reset_index(drop=True)


def blinko_customers(orders):
    """One row per customer (phone) from their orders: first order time as the
    created time, the name on their latest order, their latest real email."""
    o = orders.sort_values('order_time', kind='stable')
    by_customer = o.groupby('customer_id')
    customers = pd.DataFrame({
        'created_at': by_customer['order_time'].min(),
        'customer_name': by_customer['customer_name'].last(),
        'phone': by_customer['phone'].first(),
        'email': o[o['email'] != ''].groupby('customer_id')['email'].last(),
    })
    customers['customer_name'] = customers['customer_name'].fillna('').astype(str).str.strip()
    customers['email'] = customers['email'].fillna('')
    return customers.rename_axis('customer_id').reset_index()

# %%
## Set the run date to the first day of the current month

RUN_DATE = date.today().replace(day=1)
# RUN_DATE = datetime.strptime('2026-01-01', '%Y-%m-%d').date()  ## for ad-hoc runs

TABLE = 'ds_segmentation'

# RUN_DATE is always (re)written. Any of the BACKFILL_MONTHS months before it
# that has no rows yet is written too, so a newly connected tenant starts with
# RUN_DATE plus 3 months of history, and a month that failed is retried next run.
BACKFILL_MONTHS = 3

# Segmentation settings ("last month" = the calendar month before the run date)
TOP_PERCENTILE = 0.8   # high spenders / loyal = buyers at or above this percentile
LOYAL_MIN_ORDERS = 2   # a loyal customer has at least this many valid orders
ACTIVE_DAYS = 30       # active = a valid order within this many days before the run date

# Used only for tenants that don't have the table yet (same schema as the existing ones)
SEGMENTATION_DDL = f"""
CREATE TABLE IF NOT EXISTS {TABLE}
(
    customer_system_shopify_id String,
    segment_unsubscribed UInt8,
    segment_high_spenders UInt8,
    segment_cart_abandoners UInt8,
    segment_one_timers UInt8,
    segment_indecisive_buyers UInt8,
    segment_idle_customers UInt8,
    segment_loyal_customers UInt8,
    run_date Date,
    active_customer UInt8 DEFAULT 0
)
ENGINE = ReplacingMergeTree
ORDER BY (run_date, customer_system_shopify_id)
"""

# %%
## Reading customers, orders and abandoned checkouts for a tenant

def select_df(client, columns, from_where):
    """SELECT `columns` as a DataFrame. clickhouse_connect returns a frame with
    no columns at all when nothing matches (e.g. a month with no abandoned
    checkouts), so an empty result is rebuilt with the expected columns."""
    df = client.query_df(f"SELECT {', '.join(columns)} {from_where}")
    return df if len(df.columns) else pd.DataFrame(columns=columns)


def load_tenant_data(client, run_date):
    """Customers created up to the day before `run_date`, plus their whole order
    and abandoned-checkout history up to (not including) `run_date`, selecting only
    the columns the segments use. closed_at IS NULL keeps the current version
    of each row (older versions are kept in the same table)."""
    cut_off = run_date - timedelta(days=1)
    customers = select_df(
        client,
        ['customer_system_shopify_id', 'email_marketing_consent_state', 'sms_marketing_consent_state'],
        f"""FROM shopify_customers_transformed
           WHERE closed_at IS NULL
             AND created_at_date <= '{cut_off}'""",
    )

    # order_created_at is a timestamp, so the upper bound is "< run_date";
    # "<= cut_off" would compare against midnight and drop that whole day.
    orders = select_df(
        client,
        ['customer_system_shopify_id', 'order_system_shopify_id', 'order_created_at',
         'order_fulfillment_status', 'current_total_price'],
        f"""FROM shopify_orders_transformed
           WHERE closed_at IS NULL
             AND order_created_at < '{run_date}'""",
    )

    # Checkouts never completed, as of their current version
    carts = select_df(
        client,
        ['customer_system_shopify_id', 'order_abandonment_system_shopify_id',
         'order_abandonment_created_at'],
        f"""FROM shopify_abandonment_orders_transformed
           WHERE closed_at IS NULL
             AND order_abandonment_completed_at IS NULL
             AND order_abandonment_created_at < '{run_date}'""",
    )
    # Newer clickhouse-connect releases return timezone-aware timestamps; the
    # segments compare them with plain dates, so make them naive UTC.
    orders['order_created_at'] = blinko_naive_utc(orders['order_created_at'])
    carts['order_abandonment_created_at'] = blinko_naive_utc(carts['order_abandonment_created_at'])

    return customers, orders, carts


def load_tenant_data_blinko(client, table, run_date):
    """BlinkCo version of load_tenant_data, from the cleaned table of
    build_blinko_table plus the abandoned carts. Customers are the phones whose
    first order was before `run_date`; orders are theirs up to `run_date`, one
    row per order. A delivered order counts as fulfilled (valid); pending,
    accepted, dispatched and rejected orders don't. BlinkCo has no consent
    state (build_customer_features is called with has_consent=False).

    Carts: BlinkCo stores one row per cart ITEM with no cart id and no
    "completed" flag; a cart is a phone + its created_at. Carts whose phone has
    never ordered can't become customers here, since customers come from orders."""
    run_ts = pd.Timestamp(run_date)
    orders = blinko_orders(table)
    orders = orders[orders['order_time'] < run_ts]
    customers = pd.DataFrame({'customer_system_shopify_id': blinko_customers(orders)['customer_id'],
                              'email_marketing_consent_state': None,
                              'sms_marketing_consent_state': None})
    orders = pd.DataFrame({
        'customer_system_shopify_id': orders['customer_id'],
        'order_system_shopify_id': orders['order_id'],
        'order_created_at': orders['order_time'],
        'order_fulfillment_status': orders['status'].where(orders['status'] == 'DELIVERED'),
        'current_total_price': orders['total'],
    }).reset_index(drop=True)

    carts = pd.DataFrame(columns=['customer_system_shopify_id', 'order_abandonment_system_shopify_id',
                                  'order_abandonment_created_at'])
    if int(client.command(f'EXISTS TABLE {BLINKCO_CARTS}')):
        rows = select_df(client, ['customer_phone', 'created_at'],
                         f"FROM {BLINKCO_CARTS} WHERE closed_at IS NULL")
        rows['created_at'] = blinko_naive_utc(rows['created_at'])
        rows['customer_id'] = rows['customer_phone'].map(blinko_phone_id)
        rows = rows[rows['customer_id'].notna() & (rows['created_at'] < run_ts)]
        rows = rows.drop_duplicates(['customer_id', 'created_at'])  # one row per cart
        carts = pd.DataFrame({
            'customer_system_shopify_id': rows['customer_id'].astype('int64'),
            'order_abandonment_system_shopify_id': (rows['customer_id'].astype('int64').astype(str)
                                                    + '_' + rows['created_at'].astype(str)),
            'order_abandonment_created_at': rows['created_at'],
        }).reset_index(drop=True)

    return customers, orders, carts

# %%
## Per-customer features shared by all segments

def build_customer_features(customers, orders, carts, run_date, has_consent=True):
    """One row per customer (every row of `customers`, in the same order) with
    the order and checkout aggregates the segments are built from.

    - Orders cover each customer's whole history up to run_date; only "valid"
      orders (with a fulfillment status) count towards spend and order counts.
    - Spend is current_total_price summed over valid orders. This deliberately
      differs from ds_actuals.total_spent (Shopify's lifetime figure) and from
      02's gross revenue.
    - "Last month" is the calendar month before run_date: [its 1st, run_date).
    - Checkouts without a customer id can't be attributed and drop out.
    - has_consent=False (a source with no consent data, e.g. BlinkCo): nobody
      counts as unsubscribed, since unknown consent isn't an opt-out.
    Customers with no orders/checkouts get 0 spend and counts, and NaT dates."""
    ids = customers['customer_system_shopify_id']
    last_month_start = pd.Timestamp((run_date - timedelta(days=1)).replace(day=1))

    # Exclude orders with no fulfillment status (literal "None" string or actual NaN)
    status = orders['order_fulfillment_status']
    valid_orders = orders[status.notna() & (status != 'None')]
    valid_last_month = valid_orders[pd.to_datetime(valid_orders['order_created_at']) >= last_month_start]
    carts_last_month = carts[pd.to_datetime(carts['order_abandonment_created_at']) >= last_month_start]

    by_valid = valid_orders.groupby('customer_system_shopify_id')
    by_cart_last_month = carts_last_month.groupby('customer_system_shopify_id')

    features = pd.DataFrame({
        'total_spent': by_valid['current_total_price'].sum(),
        'valid_order_count': by_valid['order_system_shopify_id'].nunique(),
        'last_valid_order_at': by_valid['order_created_at'].max(),
        'valid_orders_last_month': (valid_last_month.groupby('customer_system_shopify_id')
                                    ['order_system_shopify_id'].nunique()),
        'abandoned_last_month': by_cart_last_month['order_abandonment_system_shopify_id'].nunique(),
        'last_abandoned_at': by_cart_last_month['order_abandonment_created_at'].max(),
        'abandoned_ever': (carts.groupby('customer_system_shopify_id')
                           ['order_abandonment_system_shopify_id'].nunique()),
    }).reindex(ids.values).reset_index(drop=True)

    features.insert(0, 'customer_system_shopify_id', ids.values)
    # Explicit dtypes so a tenant with no orders/checkouts (all-empty aggregates) still works
    features['total_spent'] = features['total_spent'].fillna(0.0).astype(float).round(2)
    for col in ('last_valid_order_at', 'last_abandoned_at'):
        features[col] = pd.to_datetime(features[col])
    count_cols = ['valid_order_count', 'valid_orders_last_month',
                  'abandoned_last_month', 'abandoned_ever']
    features[count_cols] = features[count_cols].fillna(0).astype('int64')

    # Not explicitly "subscribed" counts as unsubscribed - covers not_subscribed,
    # unsubscribed, and blank/NaN. fillna(False) is needed since nullable dtypes
    # propagate NA through .eq() instead of resolving to False.
    for channel in ('email', 'sms'):
        subscribed = customers[f'{channel}_marketing_consent_state'].eq('subscribed').fillna(False)
        features[f'{channel}_unsub'] = ~subscribed.values & has_consent

    return features

# %%
## Segment definitions

SEGMENT_COLUMNS = [
    'segment_unsubscribed', 'segment_high_spenders', 'segment_cart_abandoners',
    'segment_one_timers', 'segment_indecisive_buyers', 'segment_idle_customers',
    'segment_loyal_customers', 'active_customer',
]


def build_segments(features, run_date):
    """0/1 flag per segment per customer, shaped for upload to ds_segmentation.

    Thresholds are relative to each tenant's own buyers, never fixed amounts,
    so the rules mean the same thing for any store size or currency:
    - "Buyers" are customers with at least one valid order. Percentiles are
      computed among buyers only, so customers who never ordered can't drag a
      threshold down to 0.
    - A tenant with no buyers gets a NaN threshold; comparisons against NaN are
      False, so it simply has no high spenders / loyal customers.

    The id is written as String and run_date as Date to match the existing
    ds_segmentation schema (both are sort-key columns, so their types can't be
    changed in place)."""
    f = features
    buyers = f['valid_order_count'] > 0
    spend_threshold = f.loc[buyers, 'total_spent'].quantile(TOP_PERCENTILE)
    loyal_threshold = f.loc[buyers, 'valid_order_count'].quantile(TOP_PERCENTILE)
    active_since = pd.Timestamp(run_date) - pd.Timedelta(days=ACTIVE_DAYS)
    # A valid order after the latest abandoned checkout means the customer came back and bought
    bought_after_abandoning = f['last_valid_order_at'] > f['last_abandoned_at']

    flags = pd.DataFrame({
        # Unsubscribed only if BOTH email and SMS are non-subscribed
        'segment_unsubscribed': f['email_unsub'] & f['sms_unsub'],
        # Top buyers by spend; zero spend never qualifies, even if the threshold is 0
        'segment_high_spenders': buyers & (f['total_spent'] > 0) & (f['total_spent'] >= spend_threshold),
        # Abandoned a checkout last month and hasn't bought since
        'segment_cart_abandoners': (f['abandoned_last_month'] > 0) & ~bought_after_abandoning,
        # Exactly one valid order, ever
        'segment_one_timers': f['valid_order_count'] == 1,
        # More abandoned checkouts than valid orders, both counted over last month
        'segment_indecisive_buyers': f['abandoned_last_month'] > f['valid_orders_last_month'],
        # Never bought and never even abandoned a checkout
        'segment_idle_customers': (f['valid_order_count'] == 0) & (f['abandoned_ever'] == 0),
        # Top buyers by order count; everyone tied at the threshold is included,
        # and a one-time buyer is never loyal
        'segment_loyal_customers': ((f['valid_order_count'] >= loyal_threshold)
                                    & (f['valid_order_count'] >= LOYAL_MIN_ORDERS)),
        # A valid order in the ACTIVE_DAYS before the run date
        'active_customer': f['last_valid_order_at'] >= active_since,
    })[SEGMENT_COLUMNS].astype('uint8')

    flags.insert(0, 'customer_system_shopify_id', f['customer_system_shopify_id'].astype(str))
    flags['run_date'] = pd.Timestamp(run_date).date()
    return flags


def print_segment_summary(segments):
    """Per-segment totals and the number of customers in no segment at all."""
    total = len(segments)
    no_segment = int((segments[SEGMENT_COLUMNS].sum(axis=1) == 0).sum())
    print(f"  Total customers segmented: {total:,}")
    print("  Total in each segment:")
    for name, count in segments[SEGMENT_COLUMNS].sum().sort_values(ascending=False).items():
        print(f"    {name:<27} {count:>8,}")
    print(f"  Customers with no segment at all: {no_segment:,} ({no_segment / total:.1%})")

# %%
## Segmenting customers and writing results for every connected tenant

# The source tables each commerce source needs (BlinkCo's abandoned carts are optional)
SOURCE_TABLES = {'shopify': ('shopify_customers_transformed', 'shopify_orders_transformed',
                             'shopify_abandonment_orders_transformed'),
                 'blinkco': (BLINKCO_ORDERS,)}


def write_segments(client, run_date, segments):
    """Replace the rows for `run_date` with `segments`."""
    # mutations_sync=1 waits for the DELETE to finish before returning, so
    # the insert below can't race an in-flight mutation.
    try:
        client.command(
            f"""
            ALTER TABLE {TABLE}
            DELETE WHERE toDate(run_date) = toDate('{run_date}')
            """,
            settings={'mutations_sync': 1},
        )
    except Exception:
        print(f"    FAILED to clear existing rows for {run_date}; leaving old data in place, skipping insert.")
        raise

    try:
        client.insert_df(TABLE, segments)
        pipeline_metrics.add_rows(len(segments))
    except Exception:
        print(f"    FAILED to insert new rows; {TABLE} has NO rows for {run_date} until it is re-run.")
        raise


def months_to_write(client):
    """The BACKFILL_MONTHS months before RUN_DATE that have no rows yet, oldest
    first, followed by RUN_DATE itself (always rewritten)."""
    earlier = [RUN_DATE - relativedelta(months=k) for k in range(BACKFILL_MONTHS, 0, -1)]
    existing = client.query_df(f"""
        SELECT DISTINCT toDate(run_date) AS run_day FROM {TABLE}
        WHERE run_date >= toDate('{RUN_DATE - relativedelta(months=BACKFILL_MONTHS)}')
    """)
    have = {pd.Timestamp(d).date() for d in existing['run_day']} if len(existing.columns) else set()
    return [m for m in earlier if m not in have] + [RUN_DATE]


failed_tenants = []
failed_months = []   # (tenant, run date) that raised an error
skipped_months = []  # (tenant, run date) with no customers to segment

for tenant_db in tenants:
    source = TENANT_SOURCE[tenant_db]
    print(f"Processing tenant: {tenant_db} (source: {source})")
    client = None

    try:
        if source not in SOURCE_TABLES:
            raise ValueError(f"more than one commerce source connected ({source}); "
                             "their customers can't be merged yet")
        client = get_clickhouse_client(tenant_db)

        missing = [t for t in SOURCE_TABLES[source] if not int(client.command(f'EXISTS TABLE {t}'))]
        if missing:
            raise ValueError(f"{missing} do not exist yet (source data not loaded)")

        # Creating the table if this tenant doesn't have it yet
        client.command(SEGMENTATION_DDL)

        run_dates = months_to_write(client)
        if len(run_dates) > 1:
            print(f"  Backfilling months with no rows yet: {[str(d) for d in run_dates[:-1]]}")

        # BlinkCo: read and clean the orders once, then cut each month from them
        blinko = build_blinko_table(client) if source == 'blinkco' else None

        tenant_failed = False
        for run_date in run_dates:
            try:
                if blinko is None:
                    customers, orders, carts = load_tenant_data(client, run_date)
                else:
                    customers, orders, carts = load_tenant_data_blinko(client, blinko, run_date)
                print(f"  [{run_date}] {customers.shape[0]} customers, {orders.shape[0]} orders, "
                      f"{carts.shape[0]} abandoned checkouts found")

                if not len(customers):
                    print(f"  SKIPPED {run_date}: no customers created on or before {run_date - timedelta(days=1)}")
                    skipped_months.append((tenant_db, str(run_date)))
                    continue

                features = build_customer_features(customers, orders, carts, run_date,
                                                   has_consent=(source != 'blinkco'))
                segments = build_segments(features, run_date)
                print_segment_summary(segments)

                write_segments(client, run_date, segments)
                print(f"  {run_date}: {len(segments)} customers written")

            except Exception as exc:
                print(f"  FAILED {run_date}: {exc}")
                failed_months.append((tenant_db, str(run_date)))
                tenant_failed = True

        if tenant_failed:
            failed_tenants.append(tenant_db)
        else:
            print(f"  OK: {tenant_db}")

    except Exception as exc:
        print(f"  ERROR processing {tenant_db}: {exc}")
        failed_tenants.append(tenant_db)

    finally:
        if client is not None:
            client.close()

print("\nDone.")
if failed_tenants:
    print(f"Failed tenants ({len(failed_tenants)}): {failed_tenants}")
    if failed_months:
        print(f"Failed months ({len(failed_months)}): {failed_months}")
else:
    print("All tenants processed successfully.")
if skipped_months:
    print(f"Skipped months, no data ({len(skipped_months)}): {skipped_months}")

# %%
## Refresh Datatram/MinIO segment lists from ds_segmentation

LIST_TYPE = "data science"
# Job-only routes: no user session, each request carries a signed one-time token (below).
UPLOAD_ENDPOINT = "/api/internal/ds-lists/upload"
UPDATE_ENDPOINT = "/api/internal/ds-lists/update"
REQUEST_TIMEOUT_SECONDS = 300

# The job signs every request with its Ed25519 private key (Vault); datatram-be holds
# only the public key. Token claims and checks: datatram-be services/auth/ds_list_job.py.
JOB_TOKEN_ISSUER = "datatram-ds-list-job"
JOB_TOKEN_TYPE = "ds-list-job+jwt"
JOB_TOKEN_LIFETIME_SECONDS = 60  # the backend refuses anything longer than 120

EMAIL = "email"
FIRST_NAME = "first_name"
LAST_NAME = "last_name"
PHONE = "phone_number"

FIELDS = [EMAIL, FIRST_NAME, LAST_NAME, PHONE]
DEFAULT_HEADERS = {
    EMAIL: EMAIL,
    FIRST_NAME: FIRST_NAME,
    LAST_NAME: LAST_NAME,
    PHONE: PHONE,
}

EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")

SEGMENT_LISTS = {
    "segment_unsubscribed": "Unsubscribed",
    "segment_high_spenders": "High Spenders",
    "segment_cart_abandoners": "Cart Abandoners",
    "segment_one_timers": "One Timers",
    "segment_indecisive_buyers": "Indecisive Buyers",
    "segment_idle_customers": "Idle Customers",
    "segment_loyal_customers": "Loyal Customers",
    "active_customer": "Active Customers",
}


DATATRAM_BASE_URL_SECRET_CANDIDATES = (
    "datatram-base-url",
    "datatram-api-base-url",
    "datatram-api-url",
    "datatram-backend-url",
)


def get_datatram_base_url():
    value = os.getenv("DATATRAM_BASE_URL", "").strip()
    if value:
        return value.rstrip("/")

    for secret in DATATRAM_BASE_URL_SECRET_CANDIDATES:
        try:
            value = str(get_secret(vault, vault_mount, secret)).strip()
        except KeyError:
            continue
        if value:
            return value.rstrip("/")

    raise RuntimeError(
        "DATATRAM_BASE_URL must be set in .env (e.g. https://dev.datatram.ai or https://app.datatram.ai)"
    )


DATATRAM_BASE_URL = get_datatram_base_url()


def datatram_pg_conn():
    return psycopg2.connect(
        host=db_host,
        port=int(db_port),
        dbname=db_name,
        user=db_user,
        password=db_password,
        options=f"-c search_path={db_schema}",
    )


def normalize_list_name(name):
    return name.lower().replace(" ", "_")


def tenant_id_from_schema_name(schema_name):
    return int(str(schema_name).rsplit("_", 1)[1])


def load_job_signing_key():
    """The job's Ed25519 private key (PEM) from Vault. Never printed or logged."""
    try:
        pem = str(get_secret(vault, vault_mount, "datatram_ds_list_job_private_key")).strip()
    except KeyError:
        raise RuntimeError("Vault secret datatram-ds-list-job-private-key is missing; the list refresh cannot sign its requests")
    if "PRIVATE KEY" not in pem:
        raise RuntimeError("Vault secret datatram-ds-list-job-private-key is not a PEM private key")
    return pem


JOB_SIGNING_KEY = load_job_signing_key()


def job_token(action, tenant_id, file_bytes, custom_list_id=None):
    """A one-time token for one request: this action, this tenant (and list), this exact file."""
    now = int(time.time())
    claims = {
        "iss": JOB_TOKEN_ISSUER,
        "aud": DATATRAM_BASE_URL,
        "iat": now,
        "exp": now + JOB_TOKEN_LIFETIME_SECONDS,
        "jti": secrets.token_urlsafe(24),
        "action": action,
        "tenant_id": int(tenant_id),
        "body_sha256": hashlib.sha256(file_bytes).hexdigest(),
    }
    if custom_list_id is not None:
        claims["custom_list_id"] = int(custom_list_id)
    return jwt.encode(claims, JOB_SIGNING_KEY, algorithm="EdDSA", headers={"typ": JOB_TOKEN_TYPE})


def find_list(conn, schema, tenant_id, normalized_name):
    query = sql.SQL("""
        SELECT custom_list_id, list_type, email_address, first_name, last_name, phone_number
        FROM {schema}.custom_lists
        WHERE tenant_id = %s
          AND list_name = %s
        LIMIT 1
    """).format(schema=sql.Identifier(schema))

    with conn.cursor() as cur:
        cur.execute(query, (tenant_id, normalized_name))
        row = cur.fetchone()

    if not row:
        return None

    custom_list_id, list_type, email_h, first_h, last_h, phone_h = row

    headers = {
        EMAIL: email_h,
        FIRST_NAME: first_h,
        LAST_NAME: last_h,
        PHONE: phone_h,
    }

    return {
        "custom_list_id": int(custom_list_id),
        "list_type": list_type,
        "headers": {field: header for field, header in headers.items() if header},
    }


MIN_PHONE_DIGITS = 7
BLANK_VALUES = {"", "none", "null", "nan", "<na>"}


def clean_text(value):
    """Stripped string, or "" for None/NaN and placeholder text like 'None'."""
    if value is None or (isinstance(value, float) and value != value):
        return ""
    text = str(value).strip()
    return "" if text.lower() in BLANK_VALUES else text


def clean_phone(value):
    """The phone as stored, or "" if it has fewer than MIN_PHONE_DIGITS digits."""
    phone = clean_text(value)
    return phone if sum(ch.isdigit() for ch in phone) >= MIN_PHONE_DIGITS else ""


def clean_contacts(frame):
    """Contacts reachable by email OR phone; only rows with neither are dropped.

    An invalid email is blanked rather than dropping the row, so a customer with
    a bad email but a usable phone is still kept. De-duplicated by email when
    there is one, otherwise by phone (digits only)."""
    seen = set()
    contacts = []

    for row in frame.to_dict("records"):
        email = clean_text(row.get(EMAIL)).lower()
        if not EMAIL_RE.match(email):
            email = ""
        phone = clean_phone(row.get(PHONE))

        if not email and not phone:
            continue

        key = ("email", email) if email else ("phone", "".join(ch for ch in phone if ch.isdigit()))
        if key in seen:
            continue
        seen.add(key)

        contacts.append({
            EMAIL: email,
            FIRST_NAME: clean_text(row.get(FIRST_NAME)),
            LAST_NAME: clean_text(row.get(LAST_NAME)),
            PHONE: phone,
        })

    return contacts


def contact_mix(contacts):
    """'x email+phone, y email only, z phone only' for the run log."""
    both = sum(1 for c in contacts if c[EMAIL] and c[PHONE])
    email_only = sum(1 for c in contacts if c[EMAIL] and not c[PHONE])
    return f"{both} email+phone, {email_only} email only, {len(contacts) - both - email_only} phone only"


def to_csv_bytes(contacts, headers):
    fields = [field for field in FIELDS if field in headers]

    buffer = io.StringIO()
    writer = csv.writer(buffer)

    writer.writerow([headers[field] for field in fields])

    for contact in contacts:
        writer.writerow([contact.get(field, "") for field in fields])

    return buffer.getvalue().encode("utf-8")


def post_form(endpoint, token, data, file_name, file_bytes):
    response = requests.post(
        DATATRAM_BASE_URL + endpoint,
        headers={"Authorization": f"Bearer {token}"},
        data=data,
        files={"file": (file_name, file_bytes, "text/csv")},
        timeout=REQUEST_TIMEOUT_SECONDS,
    )

    if response.ok:
        return response.json()

    detail = response.text
    try:
        detail = response.json().get("detail", detail)
    except ValueError:
        pass

    raise RuntimeError(f"HTTP {response.status_code}: {detail}")


def table_has_column(client, table, column):
    return bool(int(client.command(f"""
        SELECT count()
        FROM system.columns
        WHERE database = currentDatabase()
          AND table = '{table}'
          AND name = '{column}'
    """)))


def required_segment_tables_ready(client):
    missing = [
        table for table in (TABLE, 'ds_actuals')
        if not int(client.command(f"EXISTS TABLE {table}"))
    ]
    if missing:
        raise ValueError(f"{missing} do not exist yet; run ds_actuals and ds_segmentation first")

    if not table_has_column(client, 'ds_actuals', 'phone'):
        raise ValueError("ds_actuals has no phone column yet; run the updated ds_actuals notebook first")


def load_segment_contacts(client):
    required_segment_tables_ready(client)

    segment_selects = ",\n            ".join(
        f"toUInt8(s.{segment_col}) AS {segment_col}"
        for segment_col in SEGMENT_LISTS
    )

    return client.query_df(f"""
        SELECT
            toString(s.customer_system_shopify_id) AS customer_system_shopify_id,
            a.email AS email,
            a.first_name AS first_name,
            a.last_name AS last_name,
            a.phone AS phone_number,
            {segment_selects}
        FROM {TABLE} s
        LEFT JOIN ds_actuals a
            ON toString(a.customer_system_shopify_id) = toString(s.customer_system_shopify_id)
           AND toDate(a.run_date) = toDate(s.run_date)
        WHERE toDate(s.run_date) = toDate('{RUN_DATE}')
    """)


def create_list(tenant_id, list_name, headers, file_name, file_bytes):
    # The backend sets the list type ("data science") and the owner (the tenant's admin).
    data = [
        ("tenant_id", str(tenant_id)),
        ("list_name", list_name),
        ("email_address", headers[EMAIL]),
        ("first_name", headers.get(FIRST_NAME, "")),
        ("last_name", headers.get(LAST_NAME, "")),
        ("phone_number", headers.get(PHONE, "")),
        ("tags", "data-science"),
        ("tags", "auto-refresh"),
    ]

    token = job_token("upload", tenant_id, file_bytes)
    return post_form(UPLOAD_ENDPOINT, token, data, file_name, file_bytes)


def replace_list(tenant_id, custom_list_id, file_name, file_bytes):
    data = [
        ("tenant_id", str(tenant_id)),
        ("custom_list_id", str(custom_list_id)),
    ]

    token = job_token("update", tenant_id, file_bytes, custom_list_id=custom_list_id)
    return post_form(UPDATE_ENDPOINT, token, data, file_name, file_bytes)


def refresh_segment_lists_for_tenant(tenant_db):
    tenant_id = tenant_id_from_schema_name(tenant_db)

    client = get_clickhouse_client(tenant_db)

    try:
        segment_contacts = load_segment_contacts(client)
    finally:
        client.close()

    if segment_contacts.empty:
        print(f"{tenant_db}: no ds_segmentation rows for {RUN_DATE}; skipping")
        return

    with datatram_pg_conn() as pg_conn:
        pg_conn.set_session(readonly=True)

        for segment_col, list_name in SEGMENT_LISTS.items():
            existing = find_list(
                pg_conn,
                db_schema,
                tenant_id,
                normalize_list_name(list_name),
            )

            members = segment_contacts[
                segment_contacts[segment_col].astype(int) == 1
            ]

            contacts = clean_contacts(members)

            if len(members) > 0 and not contacts:
                print(f"{tenant_db}: {list_name} has members but no valid email or phone; keeping existing list")
                continue

            if existing and existing["list_type"] != LIST_TYPE:
                print(f"{tenant_db}: {list_name} is not a data-science list; skipping")
                continue

            if existing and EMAIL not in existing["headers"]:
                print(f"{tenant_db}: {list_name} has no email mapping; skipping")
                continue

            if existing and PHONE not in existing["headers"]:
                # The list's CSV has no phone column, so phone-only contacts would be blank rows
                phone_only = sum(1 for c in contacts if not c[EMAIL])
                contacts = [c for c in contacts if c[EMAIL]]
                if phone_only:
                    print(f"{tenant_db}: {list_name} has no phone mapping; leaving out {phone_only} phone-only contacts")
                if len(members) > 0 and not contacts:
                    print(f"{tenant_db}: {list_name} has no valid emails and no phone mapping; keeping existing list")
                    continue

            if not existing and not contacts:
                print(f"{tenant_db}: {list_name} is empty and does not exist yet; skipping create")
                continue

            headers = existing["headers"] if existing else DEFAULT_HEADERS
            csv_bytes = to_csv_bytes(contacts, headers)
            file_name = f"{normalize_list_name(list_name)}.csv"

            if existing:
                replace_list(
                    tenant_id=tenant_id,
                    custom_list_id=existing["custom_list_id"],
                    file_name=file_name,
                    file_bytes=csv_bytes,
                )

                print(f"{tenant_db}: refreshed {list_name} with {len(contacts)} contacts ({contact_mix(contacts)})")

            else:
                create_list(
                    tenant_id=tenant_id,
                    list_name=list_name,
                    headers=headers,
                    file_name=file_name,
                    file_bytes=csv_bytes,
                )

                print(f"{tenant_db}: created {list_name} with {len(contacts)} contacts ({contact_mix(contacts)})")


failed_list_refreshes = []

tenant_names = tenants.keys() if isinstance(tenants, dict) else tenants

for tenant_db in tenant_names:
    print(f"Refreshing MinIO list uploads for tenant: {tenant_db}")

    try:
        refresh_segment_lists_for_tenant(tenant_db)
    except Exception as exc:
        print(f"ERROR refreshing lists for {tenant_db}: {exc}")
        failed_list_refreshes.append(tenant_db)


print("\nMinIO list refresh done.")

if failed_list_refreshes:
    print(f"Failed list refreshes ({len(failed_list_refreshes)}): {failed_list_refreshes}")
else:
    print("All MinIO segment lists refreshed successfully.")

pipeline_metrics.finish(success=not failed_tenants and not failed_list_refreshes)

# %%
## Verifying the upload, per tenant

for tenant_db in tenants:
    client = get_clickhouse_client(tenant_db)
    try:
        print(f"Tenant: {tenant_db}")
        if not int(client.command(f"EXISTS TABLE {TABLE}")):
            print(f"  no {TABLE} table yet\n")
            continue
        print(client.query_df(f"""
        SELECT
            run_date,
            COUNT(*) AS records
        FROM {TABLE}
        GROUP BY run_date
        ORDER BY run_date ASC
        """))
        print()
    finally:
        client.close()
