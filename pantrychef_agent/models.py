"""Pydantic domain schemas and standardized tool response envelopes.

All models enforce strict validation for PantryChef's synthetic meal planning,
pantry inventory, nutritional auditing, and multi-store grocery optimization.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class ToolEnvelope(BaseModel):
    """Consistent response contract returned by every PantryChef tool."""

    status: Literal["ok", "error", "blocked", "pending_confirmation", "cancelled"]
    tool: str
    data: dict[str, Any] = Field(default_factory=dict)
    error: str | None = None
    hint: str | None = None


class PantryItem(BaseModel):
    """Synthetic pantry inventory item with FIFO expiry tracking."""

    ingredient: str = Field(..., min_length=1)
    quantity: float = Field(..., gt=0)
    unit: str = Field(..., min_length=1)
    category: Literal["produce", "protein", "grain", "dairy", "pantry", "spice"]
    days_until_expiry: int = Field(..., ge=0)


class RecipeIngredient(BaseModel):
    """Required ingredient entry for a synthetic recipe."""

    ingredient: str
    quantity: float = Field(..., gt=0)
    unit: str


class NutritionMacros(BaseModel):
    """Per-serving nutritional profile."""

    calories: int = Field(..., ge=0)
    protein_g: int = Field(..., ge=0)
    carbs_g: int = Field(..., ge=0)
    fat_g: int = Field(..., ge=0)
    fiber_g: int = Field(..., ge=0)


class SyntheticRecipe(BaseModel):
    """Fictional recipe catalog entry."""

    recipe_id: str
    title: str
    cuisine: str
    meal_type: Literal["breakfast", "lunch", "dinner"]
    prep_minutes: int = Field(..., gt=0)
    servings: int = Field(..., ge=1)
    dietary_tags: list[str] = Field(default_factory=list)
    allergens: list[str] = Field(default_factory=list)
    ingredients: list[RecipeIngredient]
    macros_per_serving: NutritionMacros
    estimated_cost_usd: float = Field(..., ge=0.0)


class StoreOffer(BaseModel):
    """Synthetic neighborhood grocery store price listing."""

    store_name: str
    ingredient: str
    unit_price_usd: float = Field(..., gt=0.0)
    unit: str
    promo_discount_pct: int = Field(default=0, ge=0, le=50)

    @property
    def effective_price_usd(self) -> float:
        """Return unit price after promotional discount."""
        return round(self.unit_price_usd * (1.0 - self.promo_discount_pct / 100.0), 2)


class UserDietaryProfile(BaseModel):
    """Long-lived user preference profile persisted in user-scoped state & memory."""

    household_size: int = Field(default=2, ge=1, le=12)
    weekly_budget_usd: float = Field(default=60.0, gt=0.0)
    daily_calorie_target: int = Field(default=2000, ge=1200, le=4000)
    min_daily_protein_g: int = Field(default=75, ge=20, le=250)
    dietary_preferences: list[str] = Field(default_factory=list)
    allergies: list[str] = Field(default_factory=list)
    disliked_ingredients: list[str] = Field(default_factory=list)


class PlannedMeal(BaseModel):
    """One scheduled meal within a multi-day synthetic plan."""

    day: str
    meal_type: Literal["breakfast", "lunch", "dinner"]
    recipe_id: str
    title: str
    estimated_net_cost_usd: float = Field(..., ge=0.0)
    uses_expiring_items: list[str] = Field(default_factory=list)


class AuditReport(BaseModel):
    """Deterministic audit verdict produced by the Plan Auditor tools."""

    passed: bool
    allergen_violations: list[str] = Field(default_factory=list)
    dietary_violations: list[str] = Field(default_factory=list)
    budget_limit_usd: float
    estimated_grocery_cost_usd: float
    budget_compliant: bool
    avg_daily_calories: float
    avg_daily_protein_g: float
    nutrition_compliant: bool
    expiring_items_utilized: list[str] = Field(default_factory=list)
    recommendations: list[str] = Field(default_factory=list)
