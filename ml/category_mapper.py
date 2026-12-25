OPP115_CATEGORY_MAPPING = {
    "First Party Collection/Use": "Data Collection",
    "Third Party Sharing/Collection": "Data Sharing",
    "User Choice/Control": "Privacy Rights",
    "User Access, Edit and Deletion": "Privacy Rights",
    "Data Retention": "Data Retention",
    "Data Security": "Data Security",
    "Policy Change": "Changes to Terms",
    "Do Not Track": "Cookies and Tracking"
}

def map_opp115_categories(labels, valid_categories):
    mapped = set()
    for label in labels:
        category = OPP115_CATEGORY_MAPPING.get(label)
        if category and category in valid_categories:
            mapped.add(category)
    return sorted(mapped)