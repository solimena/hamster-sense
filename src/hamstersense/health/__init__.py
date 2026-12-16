"""Health-observation domain (consumer product layer).

Deliberately independent of every pose/vision engine: nothing in this package imports ``hamstersense.pose``, ``engine``, ``pipeline`` or any
model library. Owner-reported warning signs are evaluated by plain rules from the veterinary knowledge base, never by a model.
"""
