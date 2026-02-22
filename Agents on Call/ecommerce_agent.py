"""
╔══════════════════════════════════════════════════════════════════════╗
║       E-COMMERCE CONVERSION & PERSONALIZATION AGENT                  ║
║  Real-time personalization, dynamic pricing, abandoned cart recovery ║
╚══════════════════════════════════════════════════════════════════════╝

Industry Standard Platforms: Shopify · Amazon · Adobe Commerce · Salesforce Commerce
External Tools Used:
  • Scikit-learn        → Collaborative filtering & intent classification
  • Sentence-Transformers (or OpenAI embeddings) → Product similarity
  • NumPy / Pandas      → Behavioural feature engineering
  • A/B testing stats   → scipy.stats for significance testing

Model Stack:
  • Claude           → Customer-facing conversational personalisation
  • OpenAI GPT-4o    → Predictive bundling logic & revenue optimisation
  • Groq / Local     → Real-time transaction & behavioural data scoring (PII-safe)
"""

import os
import json
import uuid
import math
import random
from datetime import datetime, timezone, timedelta
from typing import Optional
from dataclasses import dataclass, field
from enum import Enum

import numpy as np
import pandas as pd
from scipy import stats

from openai import OpenAI
from anthropic import Anthropic
from groq import Groq

# Optional: sentence-transformers for product embeddings
try:
    from sentence_transformers import SentenceTransformer, util
    HAS_ST = True
    _EMBED_MODEL = SentenceTransformer("all-MiniLM-L6-v2")
except ImportError:
    HAS_ST = False
    print("ℹ️  sentence-transformers not installed — using keyword similarity fallback (pip install sentence-transformers)")

# Optional: sklearn for collaborative filter
try:
    from sklearn.metrics.pairwise import cosine_similarity
    HAS_SK = True
except ImportError:
    HAS_SK = False


# ══════════════════════════════════════════════════════
# ENUMS & CONSTANTS
# ══════════════════════════════════════════════════════
class CustomerSegment(str, Enum):
    NEW_VISITOR   = "new_visitor"
    RETURNING     = "returning"
    VIP           = "vip"
    AT_RISK       = "at_risk_churn"
    WIN_BACK      = "win_back"
    BARGAIN_HUNTER= "bargain_hunter"
    LOYALIST      = "loyalist"

class IntentSignal(str, Enum):
    BROWSING      = "browsing"
    RESEARCHING   = "researching"
    COMPARING     = "comparing"
    READY_TO_BUY  = "ready_to_buy"
    CART_HESITANT = "cart_hesitant"
    ABANDONED     = "abandoned"

class RecoveryChannel(str, Enum):
    EMAIL    = "email"
    SMS      = "sms"
    PUSH     = "push_notification"
    RETARGET = "retargeting_ad"
    POPUP    = "exit_intent_popup"

GDPR_CONSENT_REQUIRED  = True   # Enforce opt-in for personalisation
MAX_DISCOUNT_AUTO      = 0.15   # 15% max discount without human approval
PROMO_APPROVAL_THRESHOLD = 0.20  # >20% needs ops approval


# ══════════════════════════════════════════════════════
# DATA MODELS
# ══════════════════════════════════════════════════════
@dataclass
class Product:
    product_id:  str
    name:        str
    category:    str
    price:       float
    cost:        float
    inventory:   int
    tags:        list[str]
    avg_rating:  float = 4.2
    review_count:int   = 0
    description: str   = ""

@dataclass
class CustomerSession:
    session_id:     str
    customer_id:    str
    segment:        CustomerSegment
    pages_viewed:   list[str]       = field(default_factory=list)
    products_viewed:list[str]       = field(default_factory=list)
    cart_items:     list[str]       = field(default_factory=list)
    cart_value:     float           = 0.0
    session_minutes:int             = 0
    device:         str             = "desktop"
    referrer:       str             = "organic"
    gdpr_consent:   bool            = True
    purchase_history:list[str]      = field(default_factory=list)
    ltv:            float           = 0.0   # Lifetime value
    avg_order_value:float           = 0.0
    intent:         Optional[IntentSignal] = None

@dataclass
class PersonalisationResult:
    session_id:        str
    intent:            IntentSignal
    segment:           CustomerSegment
    recommended_products: list[dict]
    bundle_offer:      Optional[dict]
    dynamic_price:     Optional[dict]
    cta_message:       str
    urgency_lever:     Optional[str]   # "Only 3 left!" / "Offer ends in 2h"
    confidence:        float

@dataclass
class AbandonedCartRecovery:
    recovery_id:   str
    session_id:    str
    customer_id:   str
    cart_items:    list[str]
    cart_value:    float
    channel:       RecoveryChannel
    discount_pct:  float
    message:       str
    send_at:       str
    expected_recovery_rate: float
    approved:      bool = True

@dataclass
class ABTestResult:
    test_id:       str
    variant_a:     str
    variant_b:     str
    n_a:           int
    conv_a:        float
    n_b:           int
    conv_b:        float
    p_value:       float
    significant:   bool
    winner:        str
    lift_pct:      float


# ══════════════════════════════════════════════════════
# PRODUCT CATALOGUE (MOCK)
# ══════════════════════════════════════════════════════
CATALOGUE: list[Product] = [
    Product("P001","Sony WH-1000XM5 Headphones","electronics",349.99,180.0,45,["audio","wireless","noise-cancelling","premium"],4.8,2840,"Best-in-class ANC with 30h battery"),
    Product("P002","Apple AirPods Pro 2nd Gen","electronics",249.99,130.0,120,["audio","wireless","apple","earbuds"],4.7,5120,"Adaptive transparency, spatial audio"),
    Product("P003","Samsung 65\" QLED 4K TV","electronics",1299.99,700.0,18,["tv","4k","samsung","home-theatre"],4.6,892,"Quantum dot display, 144Hz gaming"),
    Product("P004","Bose QuietComfort 45","electronics",279.99,145.0,67,["audio","wireless","bose","noise-cancelling"],4.5,1890,"Premium comfort for all-day wear"),
    Product("P005","DJI Mini 4 Pro Drone","electronics",759.99,420.0,23,["drone","camera","outdoor","photography"],4.7,431,"4K/60fps, obstacle avoidance"),
    Product("P006","Leather Laptop Bag 15\"","accessories",89.99,35.0,200,["bag","leather","laptop","office"],4.3,680,"Full-grain leather, fits 15\" laptops"),
    Product("P007","USB-C Hub 10-in-1","electronics",49.99,18.0,350,["hub","usb-c","productivity","accessory"],4.4,2100,"4K HDMI, 100W PD, SD card reader"),
    Product("P008","Ergonomic Chair Pro","furniture",449.99,220.0,34,["chair","ergonomic","office","lumbar"],4.6,560,"Lumbar support, mesh back, armrest"),
    Product("P009","Mechanical Keyboard TKL","electronics",159.99,75.0,89,["keyboard","mechanical","gaming","rgb"],4.5,1200,"Cherry MX Red, hot-swap switches"),
    Product("P010","Wireless Charging Pad","accessories",39.99,12.0,500,["charging","wireless","qi","accessory"],4.2,3400,"15W fast wireless charging"),
]
CATALOGUE_MAP = {p.product_id: p for p in CATALOGUE}


# ══════════════════════════════════════════════════════
# PRODUCT SIMILARITY ENGINE
# ══════════════════════════════════════════════════════
class ProductSimilarityEngine:
    """
    Uses sentence-transformers embeddings for semantic similarity.
    Falls back to tag-based Jaccard similarity if not installed.
    """
    def __init__(self, products: list[Product]):
        self.products = products
        if HAS_ST:
            texts = [f"{p.name} {p.category} {' '.join(p.tags)} {p.description}" for p in products]
            self.embeddings = _EMBED_MODEL.encode(texts, convert_to_tensor=True)
            print("  ✅ Product embeddings built (sentence-transformers)")
        else:
            self.embeddings = None

    def find_similar(self, product_id: str, n: int = 3, exclude_ids: list[str] = None) -> list[Product]:
        exclude = set(exclude_ids or []) | {product_id}
        target  = CATALOGUE_MAP.get(product_id)
        if not target:
            return []

        if HAS_ST and self.embeddings is not None:
            idx     = next(i for i, p in enumerate(self.products) if p.product_id == product_id)
            target_emb = self.embeddings[idx].unsqueeze(0)
            sims    = util.cos_sim(target_emb, self.embeddings)[0].tolist()
            ranked  = sorted(enumerate(sims), key=lambda x: x[1], reverse=True)
            results = []
            for i, score in ranked:
                p = self.products[i]
                if p.product_id not in exclude and len(results) < n:
                    results.append(p)
            return results
        else:
            # Jaccard tag similarity fallback
            target_tags = set(target.tags)
            scored = []
            for p in self.products:
                if p.product_id in exclude:
                    continue
                sim = len(target_tags & set(p.tags)) / len(target_tags | set(p.tags))
                scored.append((p, sim))
            return [p for p, _ in sorted(scored, key=lambda x: x[1], reverse=True)[:n]]

    def find_by_query(self, query: str, n: int = 4) -> list[Product]:
        if HAS_ST:
            q_emb = _EMBED_MODEL.encode(query, convert_to_tensor=True)
            sims  = util.cos_sim(q_emb.unsqueeze(0), self.embeddings)[0].tolist()
            ranked = sorted(enumerate(sims), key=lambda x: x[1], reverse=True)
            return [self.products[i] for i, _ in ranked[:n]]
        else:
            q_words = set(query.lower().split())
            scored  = []
            for p in self.products:
                p_words = set(f"{p.name} {p.category} {' '.join(p.tags)}".lower().split())
                scored.append((p, len(q_words & p_words)))
            return [p for p, _ in sorted(scored, key=lambda x: x[1], reverse=True)[:n]]


# ══════════════════════════════════════════════════════
# COLLABORATIVE FILTER (MOCK INTERACTION MATRIX)
# ══════════════════════════════════════════════════════
class CollaborativeFilter:
    """
    User-item interaction matrix with cosine similarity.
    In production: replace matrix with real purchase history from data warehouse.
    """
    def __init__(self):
        # rows=customers, cols=products (P001..P010)
        np.random.seed(42)
        n_users, n_items = 200, len(CATALOGUE)
        self.matrix = np.random.randint(0, 5, (n_users, n_items)).astype(float)
        # Make it sparse-ish
        self.matrix[self.matrix < 3] = 0
        self.product_ids = [p.product_id for p in CATALOGUE]

    def recommend(self, purchased_ids: list[str], n: int = 4) -> list[Product]:
        if not purchased_ids or not HAS_SK:
            return random.sample(CATALOGUE, min(n, len(CATALOGUE)))

        # Simulate a user vector from purchase history
        user_vec = np.zeros(len(self.product_ids))
        for pid in purchased_ids:
            if pid in self.product_ids:
                user_vec[self.product_ids.index(pid)] = 4.0

        sims = cosine_similarity([user_vec], self.matrix)[0]
        # Most similar "other users"
        top_user_idxs = np.argsort(sims)[-10:]
        # What did they buy that this user hasn't?
        aggregate = self.matrix[top_user_idxs].mean(axis=0)
        for pid in purchased_ids:
            if pid in self.product_ids:
                aggregate[self.product_ids.index(pid)] = 0   # exclude already bought
        top_items = np.argsort(aggregate)[::-1][:n]
        return [CATALOGUE[i] for i in top_items if i < len(CATALOGUE)]


# ══════════════════════════════════════════════════════
# GOVERNANCE / COMPLIANCE
# ══════════════════════════════════════════════════════
class EcommerceGovernance:
    def __init__(self):
        self._audit:     list[dict] = []
        self._bias_flags:list[dict] = []
        self._approvals: dict[str, bool] = {}

    def log(self, action: str, actor: str, session_id: str, detail: str):
        entry = {"ts":datetime.now(timezone.utc).isoformat(),"action":action,
                 "actor":actor,"session_id":session_id,"detail":detail[:100]}
        self._audit.append(entry)
        print(f"  📋 [{action}] {actor}: {detail[:65]}")

    def check_gdpr(self, session: CustomerSession) -> bool:
        if GDPR_CONSENT_REQUIRED and not session.gdpr_consent:
            self.log("GDPR_BLOCK","governance",session.session_id,
                     "Personalisation blocked — no GDPR/CCPA consent")
            return False
        return True

    def check_discount_approval(self, discount_pct: float, session_id: str) -> tuple[bool, str]:
        if discount_pct > PROMO_APPROVAL_THRESHOLD:
            aprid = f"APR-{uuid.uuid4().hex[:6].upper()}"
            self._approvals[aprid] = False
            self.log("APPROVAL_REQUIRED","governance",session_id,
                     f"Discount {discount_pct:.0%} exceeds {PROMO_APPROVAL_THRESHOLD:.0%} threshold")
            print(f"  🔐 Discount approval required [{aprid}] for {discount_pct:.0%} off")
            return False, aprid
        return True, "auto_approved"

    def flag_recommendation_bias(self, recommendations: list[Product], session: CustomerSession):
        """Monitor for price-based or demographic bias in recommendations."""
        avg_price = np.mean([p.price for p in recommendations]) if recommendations else 0
        if session.ltv < 100 and avg_price > 500:
            self._bias_flags.append({
                "session_id":session.session_id,
                "concern"   : f"Low-LTV customer (${session.ltv}) served high-price items (avg ${avg_price:.0f})",
                "ts"        : datetime.now(timezone.utc).isoformat(),
            })
            self.log("BIAS_FLAG","governance",session.session_id,
                     f"High-price recs for low-LTV customer")

    def export_audit(self) -> dict:
        return {"audit":self._audit[-20:],"bias_flags":self._bias_flags}


# ══════════════════════════════════════════════════════
# A/B TEST ANALYSER
# ══════════════════════════════════════════════════════
class ABTestAnalyser:
    """Chi-squared test for conversion rate significance."""
    @staticmethod
    def analyse(test_id: str, n_a: int, conv_a: float, n_b: int, conv_b: float) -> ABTestResult:
        successes_a, successes_b = int(n_a * conv_a), int(n_b * conv_b)
        failures_a,  failures_b  = n_a - successes_a, n_b - successes_b
        contingency = [[successes_a, failures_a], [successes_b, failures_b]]
        chi2, p_value, *_ = stats.chi2_contingency(contingency)
        significant = p_value < 0.05
        lift = (conv_b - conv_a) / conv_a * 100 if conv_a > 0 else 0
        return ABTestResult(
            test_id=test_id, variant_a="Control", variant_b="Treatment",
            n_a=n_a, conv_a=conv_a, n_b=n_b, conv_b=conv_b,
            p_value=round(p_value, 4), significant=significant,
            winner="B" if conv_b > conv_a and significant else "A",
            lift_pct=round(lift, 1),
        )


# ══════════════════════════════════════════════════════
# OPENAI TOOL DEFINITIONS
# ══════════════════════════════════════════════════════
ECOM_TOOLS = [
    {"type":"function","function":{
        "name":"get_collaborative_recommendations",
        "description":"Get product recommendations based on collaborative filtering from purchase history.",
        "parameters":{"type":"object","properties":{
            "purchased_product_ids":{"type":"array","items":{"type":"string"}},
            "n":{"type":"integer","default":4},
        },"required":["purchased_product_ids"]},
    }},
    {"type":"function","function":{
        "name":"get_similar_products",
        "description":"Find semantically similar products to a given product.",
        "parameters":{"type":"object","properties":{
            "product_id":{"type":"string"},
            "n":{"type":"integer","default":3},
        },"required":["product_id"]},
    }},
    {"type":"function","function":{
        "name":"calculate_bundle_price",
        "description":"Calculate an optimal bundle price for a set of products.",
        "parameters":{"type":"object","properties":{
            "product_ids":{"type":"array","items":{"type":"string"}},
            "target_margin":{"type":"number","default":0.35},
        },"required":["product_ids"]},
    }},
    {"type":"function","function":{
        "name":"calculate_dynamic_price",
        "description":"Calculate a dynamic/personalised price for a product based on demand and customer segment.",
        "parameters":{"type":"object","properties":{
            "product_id":{"type":"string"},
            "segment":{"type":"string"},
            "inventory_level":{"type":"integer"},
        },"required":["product_id","segment"]},
    }},
    {"type":"function","function":{
        "name":"get_ab_test_results",
        "description":"Analyse A/B test statistical significance for a conversion optimisation experiment.",
        "parameters":{"type":"object","properties":{
            "test_id":{"type":"string"},
            "n_control":{"type":"integer"},
            "conv_control":{"type":"number"},
            "n_treatment":{"type":"integer"},
            "conv_treatment":{"type":"number"},
        },"required":["test_id","n_control","conv_control","n_treatment","conv_treatment"]},
    }},
]


# ══════════════════════════════════════════════════════
# E-COMMERCE PERSONALIZATION AGENT
# ══════════════════════════════════════════════════════
class EcommercePersonalisationAgent:
    def __init__(self):
        self.claude    = Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY",""))
        self.openai    = OpenAI(api_key=os.environ.get("OPENAI_API_KEY",""))
        self.groq      = Groq(api_key=os.environ.get("GROQ_API_KEY",""))
        self.groq_model= "llama-3.3-70b-versatile"

        self.similarity  = ProductSimilarityEngine(CATALOGUE)
        self.collab      = CollaborativeFilter()
        self.governance  = EcommerceGovernance()
        self.ab_analyser = ABTestAnalyser()

    # ── Step 1: Classify intent (Groq — local, real-time) ─────────────────────
    def classify_intent(self, session: CustomerSession) -> IntentSignal:
        signals = {
            "pages_viewed": session.pages_viewed[-5:],
            "products_viewed": session.products_viewed[-5:],
            "cart_items": session.cart_items,
            "cart_value": session.cart_value,
            "session_minutes": session.session_minutes,
            "referrer": session.referrer,
        }
        resp = self.groq.chat.completions.create(
            model=self.groq_model,
            messages=[
                {"role":"system","content":(
                    "Classify customer purchase intent from session data. Return JSON: "
                    '{"intent":"browsing|researching|comparing|ready_to_buy|cart_hesitant|abandoned",'
                    '"confidence":0.0-1.0,"reason":str}'
                )},
                {"role":"user","content":f"Session: {json.dumps(signals)}"},
            ],
        )
        raw = resp.choices[0].message.content.strip()
        raw = raw.removeprefix("```json").removeprefix("```").removesuffix("```").strip()
        try:
            data   = json.loads(raw)
            intent = IntentSignal(data.get("intent","browsing"))
        except Exception:
            intent = IntentSignal.BROWSING
        self.governance.log("INTENT_CLASSIFIED","groq_local",session.session_id,
                            f"intent={intent.value}")
        return intent

    # ── Step 2: Revenue optimisation — bundles + dynamic pricing (GPT-4o) ──────
    def optimise_revenue(self, session: CustomerSession, intent: IntentSignal) -> dict:
        if not session.products_viewed:
            return {}

        # Build context
        viewed_products = [CATALOGUE_MAP[pid] for pid in session.products_viewed[:3] if pid in CATALOGUE_MAP]
        cart_products   = [CATALOGUE_MAP[pid] for pid in session.cart_items if pid in CATALOGUE_MAP]

        product_ctx = "\n".join(
            f"- {p.product_id}: {p.name} ${p.price} (inventory:{p.inventory}, margin:{(p.price-p.cost)/p.price:.0%})"
            for p in (viewed_products + cart_products)[:5]
        )
        ctx = (
            f"Customer: {session.segment.value} | LTV: ${session.ltv} | AOV: ${session.avg_order_value}\n"
            f"Intent: {intent.value} | Cart: ${session.cart_value:.2f}\n"
            f"Products in context:\n{product_ctx}\n\n"
            f"Max auto-discount: {MAX_DISCOUNT_AUTO:.0%}\n"
            f"Task: Recommend 1 bundle offer and 1 dynamic pricing adjustment to maximise revenue."
        )
        messages = [
            {"role":"system","content":"You are an e-commerce revenue optimisation engine. Use tools to build bundle and pricing recommendations. Return JSON only."},
            {"role":"user","content":ctx},
        ]
        response = self.openai.chat.completions.create(
            model="gpt-4o", messages=messages,
            tools=ECOM_TOOLS, tool_choice="auto",
        )
        msg = response.choices[0].message
        result_data = {}

        if msg.tool_calls:
            messages.append(msg)
            for tc in msg.tool_calls:
                fn   = tc.function.name
                args = json.loads(tc.function.arguments)
                res  = self._run_tool(fn, args, session)
                self.governance.log(f"TOOL:{fn}","gpt4o",session.session_id,str(args)[:60])
                messages.append({"role":"tool","tool_call_id":tc.id,"content":json.dumps(res)})
                result_data[fn] = res

            # Final synthesis
            final = self.openai.chat.completions.create(
                model="gpt-4o", messages=messages,
                response_format={"type":"json_object"},
            )
            try:
                result_data["synthesis"] = json.loads(final.choices[0].message.content)
            except Exception:
                pass

        return result_data

    def _run_tool(self, name: str, args: dict, session: CustomerSession) -> dict:
        if name == "get_collaborative_recommendations":
            recs = self.collab.recommend(args.get("purchased_product_ids",[]), args.get("n",4))
            return {"recommendations": [{"id":p.product_id,"name":p.name,"price":p.price} for p in recs]}
        elif name == "get_similar_products":
            sims = self.similarity.find_similar(args["product_id"], args.get("n",3),
                                                 exclude_ids=session.products_viewed)
            return {"similar": [{"id":p.product_id,"name":p.name,"price":p.price} for p in sims]}
        elif name == "calculate_bundle_price":
            products  = [CATALOGUE_MAP[pid] for pid in args["product_ids"] if pid in CATALOGUE_MAP]
            total_rrp = sum(p.price for p in products)
            total_cost= sum(p.cost  for p in products)
            margin    = args.get("target_margin", 0.35)
            bundle_price = round(max(total_rrp * 0.88, total_cost / (1 - margin)), 2)
            discount_pct = round(1 - bundle_price / total_rrp, 3)
            approved, _ = self.governance.check_discount_approval(discount_pct, session.session_id)
            return {
                "bundle_price": bundle_price,
                "rrp_total":    round(total_rrp, 2),
                "savings":      round(total_rrp - bundle_price, 2),
                "discount_pct": discount_pct,
                "products":     [p.name for p in products],
                "approved":     approved,
            }
        elif name == "calculate_dynamic_price":
            product   = CATALOGUE_MAP.get(args["product_id"])
            if not product:
                return {"error":"Product not found"}
            inv_factor   = 1.05 if product.inventory < 30 else 0.97
            segment_mult = {"vip":0.95,"bargain_hunter":0.93,"new_visitor":1.0,
                            "returning":0.98,"loyalist":0.96}.get(args.get("segment",""),1.0)
            dynamic_price= round(product.price * inv_factor * segment_mult, 2)
            return {
                "original_price": product.price,
                "dynamic_price":  dynamic_price,
                "discount_pct":   round(1 - dynamic_price/product.price, 3),
                "reason":         f"inv_factor={inv_factor:.2f} segment_mult={segment_mult:.2f}",
            }
        elif name == "get_ab_test_results":
            result = self.ab_analyser.analyse(
                args["test_id"], args["n_control"], args["conv_control"],
                args["n_treatment"], args["conv_treatment"],
            )
            return result.__dict__
        return {"error": f"Unknown tool: {name}"}

    # ── Step 3: Conversational personalisation message (Claude) ───────────────
    def generate_personalisation_message(self, session: CustomerSession, intent: IntentSignal,
                                          revenue_data: dict, recommendations: list[Product]) -> str:
        rec_text = "\n".join(f"- {p.name}: ${p.price}" for p in recommendations[:3])
        bundle   = revenue_data.get("calculate_bundle_price", {})
        bundle_text = ""
        if bundle and bundle.get("approved"):
            bundle_text = f"\nBundle opportunity: {', '.join(bundle.get('products',[]))} for ${bundle.get('bundle_price')} (save ${bundle.get('savings')})"

        prompt = f"""
Generate a brief, warm, highly personalised product recommendation message.

Customer: {session.segment.value} | LTV: ${session.ltv:.0f} | Device: {session.device}
Intent: {intent.value} | Cart value: ${session.cart_value:.2f}
Referrer: {session.referrer}

Recommendations:
{rec_text}
{bundle_text}

Guidelines:
- Match tone to segment: VIP = concierge warmth, Bargain Hunter = deal-focused, New Visitor = welcoming
- For cart_hesitant: address hesitation, maybe add social proof
- For abandoned: create urgency without being pushy  
- Keep to 2-3 sentences max
- Never mention internal discount percentages directly
"""
        resp = self.claude.messages.create(
            model="claude-3-5-sonnet-20241022" if os.environ.get("ANTHROPIC_API_KEY") else "claude-3-haiku-20240307",
            max_tokens=200,
            system="You are an expert e-commerce copywriter. Write personalised, conversion-focused messages.",
            messages=[{"role":"user","content":prompt}],
        )
        self.governance.log("MESSAGE_GENERATED","claude",session.session_id,resp.content[0].text[:60])
        return resp.content[0].text

    # ── Step 4: Build abandoned cart recovery ──────────────────────────────────
    def build_cart_recovery(self, session: CustomerSession) -> AbandonedCartRecovery:
        # Segment-based discount logic
        segment_discounts = {
            CustomerSegment.VIP:          0.05,
            CustomerSegment.LOYALIST:     0.08,
            CustomerSegment.RETURNING:    0.10,
            CustomerSegment.NEW_VISITOR:  0.05,
            CustomerSegment.AT_RISK:      0.12,
            CustomerSegment.WIN_BACK:     0.15,
            CustomerSegment.BARGAIN_HUNTER: 0.15,
        }
        discount_pct = segment_discounts.get(session.segment, 0.10)
        approved, aprid = self.governance.check_discount_approval(discount_pct, session.session_id)

        # Choose recovery channel by segment + device
        channel_map = {
            CustomerSegment.VIP: RecoveryChannel.EMAIL,
            CustomerSegment.BARGAIN_HUNTER: RecoveryChannel.SMS,
        }
        channel = channel_map.get(session.segment,
                    RecoveryChannel.PUSH if session.device == "mobile" else RecoveryChannel.EMAIL)

        # Recovery message (Claude)
        cart_items_text = ", ".join(
            CATALOGUE_MAP[pid].name for pid in session.cart_items[:3] if pid in CATALOGUE_MAP
        )
        resp = self.claude.messages.create(
            model="claude-3-5-sonnet-20241022" if os.environ.get("ANTHROPIC_API_KEY") else "claude-3-haiku-20240307",
            max_tokens=120,
            system="Write a short, compelling abandoned cart recovery message. No jargon. Warm and personal.",
            messages=[{"role":"user","content":(
                f"Cart: {cart_items_text} (${session.cart_value:.2f})\n"
                f"Segment: {session.segment.value}\n"
                f"Channel: {channel.value}\n"
                f"Discount: {discount_pct:.0%} off\n"
                f"Write recovery message (1-2 sentences, {channel.value} appropriate length)."
            )}],
        )
        message = resp.content[0].text

        recovery = AbandonedCartRecovery(
            recovery_id    = f"REC-{uuid.uuid4().hex[:8].upper()}",
            session_id     = session.session_id,
            customer_id    = session.customer_id,
            cart_items     = session.cart_items,
            cart_value     = session.cart_value,
            channel        = channel,
            discount_pct   = discount_pct,
            message        = message,
            send_at        = (datetime.now(timezone.utc) + timedelta(hours=1)).isoformat(),
            expected_recovery_rate = {0.05:0.12, 0.10:0.18, 0.15:0.24}.get(discount_pct, 0.15),
            approved       = approved,
        )
        self.governance.log("RECOVERY_BUILT","system",session.session_id,
                            f"channel={channel.value} discount={discount_pct:.0%} approved={approved}")
        return recovery

    # ── Step 5: Generate urgency/social-proof lever ────────────────────────────
    def get_urgency_lever(self, product_ids: list[str]) -> Optional[str]:
        for pid in product_ids:
            p = CATALOGUE_MAP.get(pid)
            if p:
                if p.inventory < 10:
                    return f"⚡ Only {p.inventory} left in stock!"
                if p.inventory < 30:
                    return f"🔥 Selling fast — only {p.inventory} remaining"
        return None

    # ── MAIN: Personalise session ──────────────────────────────────────────────
    def personalise(self, session: CustomerSession) -> dict:
        print(f"\n{'═'*65}")
        print(f"🛍️   E-COMMERCE PERSONALISATION — Session {session.session_id}")
        print(f"     Segment: {session.segment.value} | LTV: ${session.ltv:.0f} | Device: {session.device}")
        print(f"{'═'*65}")

        # GDPR check first
        if not self.governance.check_gdpr(session):
            return {"session_id": session.session_id, "status": "gdpr_blocked",
                    "message": "Personalisation disabled — customer consent required"}

        # 1 Classify intent
        intent = self.classify_intent(session)
        session.intent = intent
        print(f"  🎯 Intent: {intent.value}")

        # 2 Get recommendations (multi-signal)
        sim_recs   = []
        collab_recs= []
        if session.products_viewed:
            sim_recs = self.similarity.find_similar(
                session.products_viewed[-1], n=3, exclude_ids=session.products_viewed
            )
        if session.purchase_history:
            collab_recs = self.collab.recommend(session.purchase_history, n=3)
        # Merge and deduplicate
        all_recs = {p.product_id: p for p in (sim_recs + collab_recs)}.values()
        recommendations = list(all_recs)[:4]

        # Bias check
        self.governance.flag_recommendation_bias(recommendations, session)
        print(f"  📦 Recommendations: {[p.name[:25] for p in recommendations]}")

        # 3 Revenue optimisation (bundle + dynamic price)
        revenue_data = self.optimise_revenue(session, intent)

        # 4 Personalised message (Claude)
        message = self.generate_personalisation_message(session, intent, revenue_data, recommendations)
        print(f"  💬 Message: {message[:100]}...")

        # 5 Urgency lever
        urgency = self.get_urgency_lever(session.products_viewed + session.cart_items)
        if urgency:
            print(f"  ⚡ Urgency: {urgency}")

        # 6 Cart recovery if abandoned
        recovery = None
        if intent in [IntentSignal.CART_HESITANT, IntentSignal.ABANDONED] and session.cart_items:
            recovery = self.build_cart_recovery(session)
            print(f"  📧 Recovery: {recovery.channel.value} | discount={recovery.discount_pct:.0%} | approved={recovery.approved}")

        result = PersonalisationResult(
            session_id           = session.session_id,
            intent               = intent,
            segment              = session.segment,
            recommended_products = [{"id":p.product_id,"name":p.name,"price":p.price} for p in recommendations],
            bundle_offer         = revenue_data.get("calculate_bundle_price"),
            dynamic_price        = revenue_data.get("calculate_dynamic_price"),
            cta_message          = message,
            urgency_lever        = urgency,
            confidence           = 0.82,
        )

        print(f"\n  ✅ Personalisation complete")
        return {
            "session_id"          : session.session_id,
            "intent"              : intent.value,
            "segment"             : session.segment.value,
            "recommendations"     : result.recommended_products,
            "bundle_offer"        : result.bundle_offer,
            "dynamic_price"       : result.dynamic_price,
            "cta_message"         : message,
            "urgency"             : urgency,
            "recovery_scheduled"  : recovery.__dict__ if recovery else None,
            "audit_entries"       : len(self.governance.export_audit()["audit"]),
        }

    # ── Run A/B test analysis ──────────────────────────────────────────────────
    def analyse_ab_test(self, test_id: str, n_a: int, conv_a: float,
                        n_b: int, conv_b: float) -> ABTestResult:
        result = self.ab_analyser.analyse(test_id, n_a, conv_a, n_b, conv_b)
        self.governance.log("AB_TEST_ANALYSED","system",test_id,
                            f"p={result.p_value} significant={result.significant} winner={result.winner}")
        return result


# ══════════════════════════════════════════════════════
# DEMO
# ══════════════════════════════════════════════════════
if __name__ == "__main__":
    agent = EcommercePersonalisationAgent()

    sessions = [
        CustomerSession(
            session_id="SES-001", customer_id="CUST-VIP-100",
            segment=CustomerSegment.VIP, ltv=4500, avg_order_value=320,
            pages_viewed=["homepage","electronics","headphones"],
            products_viewed=["P001","P004","P002"],
            cart_items=["P001"], cart_value=349.99,
            session_minutes=18, device="desktop",
            purchase_history=["P003","P007"], gdpr_consent=True,
        ),
        CustomerSession(
            session_id="SES-002", customer_id="CUST-NEW-201",
            segment=CustomerSegment.NEW_VISITOR, ltv=0, avg_order_value=0,
            pages_viewed=["homepage","sale","electronics"],
            products_viewed=["P002","P010"], cart_items=[],
            cart_value=0, session_minutes=4, device="mobile",
            referrer="instagram_ad", gdpr_consent=True,
        ),
        CustomerSession(
            session_id="SES-003", customer_id="CUST-ATRISK-305",
            segment=CustomerSegment.AT_RISK, ltv=1200, avg_order_value=180,
            pages_viewed=["electronics","cart"],
            products_viewed=["P005","P009"], cart_items=["P005","P009"],
            cart_value=919.98, session_minutes=25, device="mobile",
            gdpr_consent=True, intent=IntentSignal.CART_HESITANT,
        ),
    ]

    for session in sessions:
        result = agent.personalise(session)
        print(f"\n  📊 Summary: intent={result['intent']}, recs={len(result['recommendations'])}")
        print("─"*65)

    # A/B test analysis
    print(f"\n{'═'*65}")
    print("📊 A/B TEST ANALYSIS — Homepage Banner vs Personalised Hero")
    ab = agent.analyse_ab_test("test_homepage_hero", 1200, 0.032, 1180, 0.041)
    print(f"  Control: {ab.conv_a:.1%} | Treatment: {ab.conv_b:.1%}")
    print(f"  Lift: {ab.lift_pct:+.1f}% | p-value: {ab.p_value:.4f} | Significant: {ab.significant}")
    print(f"  Winner: Variant {ab.winner}")
