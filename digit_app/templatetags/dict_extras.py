# digit_app/templatetags/dict_extras.py

from django import template

register = template.Library()

@register.filter
def get_item(dictionary, key):
    """
    Template filter to get dictionary item by key.
    Usage: {{ dictionary|get_item:key }}
    """
    if dictionary is None:
        return 0
    
    # Convert key to appropriate type if needed
    try:
        # Try to convert key to integer if it looks like a number
        if str(key).isdigit():
            key = int(key)
    except (ValueError, TypeError):
        pass
    
    return dictionary.get(key, 0)

@register.filter
def mul(value, arg):
    """
    Template filter to multiply two values.
    Usage: {{ value|mul:arg }}
    """
    try:
        return float(value) * float(arg)
    except (ValueError, TypeError):
        return 0

@register.filter
def div(value, arg):
    """
    Template filter to divide two values.
    Usage: {{ value|div:arg }}
    """
    try:
        if float(arg) == 0:
            return 0
        return float(value) / float(arg)
    except (ValueError, TypeError):
        return 0