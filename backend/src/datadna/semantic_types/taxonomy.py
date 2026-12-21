"""Shared semantic labels. Abstention is independent of the predicted label."""

from enum import StrEnum


class SemanticType(StrEnum):
    PERSON_NAME = "person_name"
    ID = "id"
    EMAIL = "email"
    PHONE = "phone"
    ADDRESS = "address"
    CITY = "city"
    COUNTRY = "country"
    POSTAL_CODE = "postal_code"
    DATE = "date"
    DATETIME = "datetime"
    AMOUNT = "amount"
    QUANTITY = "quantity"
    PERCENTAGE = "percentage"
    CATEGORY = "category"
    BOOLEAN = "boolean"
    FREE_TEXT = "free_text"
    URL = "url"
    OTHER = "other"
