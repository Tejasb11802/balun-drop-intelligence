import math

import pandas as pd

COLORWAYS = [
    "Black/Black", "Butter", "Oatmeal", "Slate Blue", "White/White", "Red",
    "Pink", "Ice Blue", "Mint", "Cream", "Pistachio",
]

SIZES = list(range(4, 15))

# Metro populations are rounded 2023 Census MSA estimates, in millions.
METROS = [
    ("New York", "NY", 19.5, 40.71, -74.01),
    ("Los Angeles", "CA", 12.8, 34.05, -118.24),
    ("Chicago", "IL", 9.3, 41.88, -87.63),
    ("Dallas", "TX", 8.1, 32.78, -96.80),
    ("Houston", "TX", 7.5, 29.76, -95.37),
    ("Atlanta", "GA", 6.3, 33.75, -84.39),
    ("Washington", "DC", 6.3, 38.91, -77.04),
    ("Philadelphia", "PA", 6.2, 39.95, -75.17),
    ("Miami", "FL", 6.2, 25.76, -80.19),
    ("Phoenix", "AZ", 5.1, 33.45, -112.07),
    ("Boston", "MA", 4.9, 42.36, -71.06),
    ("Riverside", "CA", 4.7, 33.95, -117.40),
    ("San Francisco", "CA", 4.6, 37.77, -122.42),
    ("Detroit", "MI", 4.3, 42.33, -83.05),
    ("Seattle", "WA", 4.0, 47.61, -122.33),
    ("Minneapolis", "MN", 3.7, 44.98, -93.27),
    ("Tampa", "FL", 3.3, 27.95, -82.46),
    ("San Diego", "CA", 3.3, 32.72, -117.16),
    ("Denver", "CO", 3.0, 39.74, -104.99),
    ("Orlando", "FL", 2.8, 28.54, -81.38),
    ("Charlotte", "NC", 2.8, 35.23, -80.84),
    ("Baltimore", "MD", 2.8, 39.29, -76.61),
    ("St. Louis", "MO", 2.8, 38.63, -90.20),
    ("San Antonio", "TX", 2.7, 29.42, -98.49),
    ("Austin", "TX", 2.5, 30.27, -97.74),
    ("Portland", "OR", 2.5, 45.52, -122.68),
    ("Sacramento", "CA", 2.4, 38.58, -121.49),
    ("Pittsburgh", "PA", 2.4, 40.44, -79.99),
    ("Las Vegas", "NV", 2.3, 36.17, -115.14),
    ("Cincinnati", "OH", 2.3, 39.10, -84.51),
    ("Kansas City", "MO", 2.2, 39.10, -94.58),
    ("Columbus", "OH", 2.2, 39.96, -83.00),
    ("Indianapolis", "IN", 2.1, 39.77, -86.16),
    ("Cleveland", "OH", 2.2, 41.50, -81.69),
    ("Nashville", "TN", 2.1, 36.16, -86.78),
    ("Raleigh", "NC", 1.5, 35.78, -78.64),
    ("Memphis", "TN", 1.3, 35.15, -90.05),
    ("New Orleans", "LA", 1.0, 29.95, -90.07),
]

ALIASES = {
    "nyc": "New York", "new york city": "New York", "la": "Los Angeles",
    "l.a.": "Los Angeles", "chi": "Chicago", "chi-town": "Chicago",
    "atl": "Atlanta", "dc": "Washington", "d.c.": "Washington",
    "philly": "Philadelphia", "sf": "San Francisco", "bay area": "San Francisco",
    "cincy": "Cincinnati", "nola": "New Orleans", "vegas": "Las Vegas",
    "h-town": "Houston", "dfw": "Dallas", "kc": "Kansas City",
    "stl": "St. Louis", "the d": "Detroit",
}

FULFILLMENT_CENTERS = {
    "Columbus, OH": (39.96, -83.00),
    "Memphis, TN": (35.15, -90.05),
    "Louisville, KY": (38.25, -85.76),
    "Dallas, TX": (32.78, -96.80),
    "Inland Empire, CA": (34.06, -117.65),
    "Newark, NJ": (40.74, -74.17),
}


def metro_table():
    return pd.DataFrame(METROS, columns=["metro", "state", "pop_m", "lat", "lon"])


def haversine_miles(lat1, lon1, lat2, lon2):
    r = 3958.8
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = p2 - p1
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))
