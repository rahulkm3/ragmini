"""Small self-contained corpus + gold retrieval set, themed on the Indian
agri-economy (ties to the author's Trikaal project). Kept in-repo so the demo
runs with zero external downloads."""

DOCS = [
  {"id": "msp_wheat", "text": "The Minimum Support Price (MSP) for wheat is announced by the Government of India before each rabi sowing season. MSP sets a floor price at which government agencies procure wheat from farmers, insulating them from market price crashes. Procurement is concentrated in Punjab, Haryana, and Madhya Pradesh."},
  {"id": "monsoon", "text": "The southwest monsoon, arriving in June, delivers about 70 percent of India's annual rainfall and is the single largest driver of kharif crop output. A deficient monsoon raises food inflation and rural distress; the India Meteorological Department issues seasonal forecasts that move agri-commodity markets."},
  {"id": "mandi", "text": "Agricultural mandis are regulated wholesale markets where farmers sell produce through licensed commission agents. Prices discovered in benchmark mandis such as Lasalgaon for onions or Indore for soybean are closely watched signals for the physical trade and for derivatives on exchanges like NCDEX."},
  {"id": "onion_volatility", "text": "Onion prices in India are notoriously volatile, driven by perishability, monsoon timing, and periodic export bans. The Lasalgaon mandi in Maharashtra is the country's largest onion market and its daily arrivals and modal price are a leading indicator for retail onion inflation."},
  {"id": "fertilizer_subsidy", "text": "India runs one of the world's largest fertilizer subsidy programs. Urea is sold to farmers at a statutory price far below cost, with the difference paid to manufacturers. Subsidy outgo is highly sensitive to global natural gas prices, since gas is the key feedstock for urea production."},
  {"id": "food_inflation", "text": "Food and beverages carry a large weight in India's Consumer Price Index, so swings in vegetable and cereal prices dominate headline CPI. The Reserve Bank of India watches food inflation closely, though it looks through transient vegetable spikes when setting the policy repo rate."},
  {"id": "ncdex", "text": "The National Commodity and Derivatives Exchange (NCDEX) offers futures on agricultural commodities including guar, soybean, and chana. Liquidity is thinner than in metals or energy, and regulatory suspensions of specific contracts during price spikes are a recurring feature of Indian agri-derivatives."},
  {"id": "export_ban", "text": "India periodically imposes export restrictions on staples such as rice, wheat, and onions to control domestic food inflation. These bans are announced with little warning, cause sharp moves in global prices given India's large share of world rice exports, and complicate the physical trade."},
]

# gold: which docs are truly relevant to each query. "hard" flags queries whose
# surface words overlap a WRONG doc, testing whether retrieval beats lexical bait.
GOLD = [
  {"query": "How does the government guarantee a floor price for wheat?", "relevant": ["msp_wheat"], "hard": False},
  {"query": "What determines kharif crop output the most?", "relevant": ["monsoon"], "hard": False},
  {"query": "Where are onion prices discovered and why are they volatile?", "relevant": ["onion_volatility", "mandi"], "hard": False},
  {"query": "Why is the urea subsidy sensitive to global gas prices?", "relevant": ["fertilizer_subsidy"], "hard": False},
  {"query": "Does the RBI raise rates every time vegetable prices spike?", "relevant": ["food_inflation"], "hard": True},
  {"query": "Why does India suddenly ban rice exports?", "relevant": ["export_ban"], "hard": False},
  {"query": "Which exchange lists guar and soybean futures?", "relevant": ["ncdex"], "hard": False},
  {"query": "What is the price floor mechanism that protects Punjab farmers?", "relevant": ["msp_wheat"], "hard": True},
]
