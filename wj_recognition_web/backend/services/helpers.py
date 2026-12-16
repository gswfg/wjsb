from config import MODE_LABELS


def paginate(total, page, per_page):
    pages = max(1, (total + per_page - 1) // per_page)
    page = min(max(1, page), pages)
    return page, pages


def record_to_dict(record, username=None):
    data = {
        'id': record.id,
        'user_id': record.user_id,
        'mode': record.mode,
        'mode_label': MODE_LABELS.get(record.mode, record.mode),
        'predicted': record.predicted,
        'confidence': record.confidence,
        'image': record.image,
        'created_at': record.created_at,
    }
    if username is not None:
        data['username'] = username
    return data


def user_to_dict(user):
    return {
        'id': user.id,
        'username': user.username,
        'role': user.role,
        'is_active': bool(user.is_active),
        'created_at': user.created_at,
    }
