"""Palette schema adapters: strings are character sets; lists also retain compounds."""
ALIASES={'vert_chars':'vertical','horiz_chars':'horizontal','diag_lr':'diag_down','diag_rl':'diag_up'}
PURE_H=set('-‐－―─━￣_＿一')
PURE_V=set('|｜lｌiｉ!丨')
def role_name(name):
    if name.startswith(('eyes_up','eye_upper')):return 'eye_upper'
    if name.startswith(('eyes_low','eye_lower')):return 'eye_lower'
    return ALIASES.get(name,name)
def normalize(palette,macros=True):
    roles={};tokens=set()
    for name,values in palette.items():
        if name.startswith('_'):continue
        role=role_name(name);values=list(values) if isinstance(values,str) else values
        for token in values:
            if not isinstance(token,str) or not token:continue
            # Membership and phrase registration are separate. A long set no
            # longer loses its per-character role when its phrase is too wide.
            for char in token:
                if char.isspace():continue
                roles.setdefault(char,set()).add(role);tokens.add(char)
            if macros and len(token)>1:roles.setdefault(token,set()).add(role);tokens.add(token)
    return roles,tokens
