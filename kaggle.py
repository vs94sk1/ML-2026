import os
import re
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from sklearn.preprocessing import MultiLabelBinarizer
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_squared_error

# 1
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
train = pd.read_csv(os.path.join(BASE_DIR, 'train_data.csv'))
test = pd.read_csv(os.path.join(BASE_DIR, 'test_data.csv'))
print('train:', train.shape, 'test:', test.shape)

TARGET = 'Rating Average'


def fix_numeric(df):
    df = df.copy()
    num_cols = ['Year Published', 'Min Players', 'Max Players',
                'Play Time', 'Min Age', 'Users Rated',
                'Rating Average', 'BGG Rank',
                'Complexity Average', 'Owned Users']
    for c in num_cols:
        if c in df.columns:
            df[c] = (df[c].astype(str)
                     .str.replace(' ', '', regex=False)
                     .str.replace(',', '.', regex=False))
            df[c] = pd.to_numeric(df[c], errors='coerce')
    return df


train = fix_numeric(train)
test = fix_numeric(test)
print('Rating Average dtype:', train['Rating Average'].dtype)



# 3
def parse_list(x):
    if pd.isna(x):
        return []
    if isinstance(x, list):
        return x
    s = str(x).strip()
    if s.startswith('[') and s.endswith(']'):
        s = s[1:-1]
        parts = re.split(r",\s*", s)
        return [p.strip().strip("'\"") for p in parts if p.strip()]
    if ',' in s:
        return [p.strip() for p in s.split(',') if p.strip()]
    return [s] if s else []


for col in ['Mechanics', 'Domains']:
    if col in train.columns:
        train[col] = train[col].apply(parse_list)
        test[col] = test[col].apply(parse_list)



# 4
def basic_features(df):
    df = df.copy()


    if 'Year Published' in df.columns:
        df.loc[df['Year Published'] < 1900, 'Year Published'] = np.nan


    if 'Users Rated' in df.columns:
        df['log_users_rated'] = np.log1p(df['Users Rated'].clip(lower=0))
    if 'Owned Users' in df.columns:
        df['log_owned'] = np.log1p(df['Owned Users'].clip(lower=0))
    if 'Play Time' in df.columns:
        df['log_play_time'] = np.log1p(df['Play Time'].clip(lower=0))


    if {'Max Players', 'Min Players'}.issubset(df.columns):
        df['players_range'] = df['Max Players'] - df['Min Players']
        df['players_avg'] = (df['Max Players'] + df['Min Players']) / 2
    if {'Play Time', 'Max Players'}.issubset(df.columns):
        df['time_per_player'] = df['Play Time'] / df['Max Players'].replace(0, np.nan)
    if {'Complexity Average', 'Play Time'}.issubset(df.columns):
        df['complexity_x_time'] = df['Complexity Average'] * df['Play Time']
    if {'Complexity Average', 'Min Age'}.issubset(df.columns):
        df['complexity_x_age'] = df['Complexity Average'] * df['Min Age']


    if 'Min Players' in df.columns:
        df['is_solo'] = (df['Min Players'] == 1).astype(int)
    if 'Name' in df.columns:
        df['name_len'] = df['Name'].fillna('').str.len()
        df['name_words'] = df['Name'].fillna('').str.split().str.len()
        df['name_has_digit'] = df['Name'].fillna('').str.contains(r'\d').astype(int)
        name_lower = df['Name'].fillna('').str.lower()
        df['is_expansion'] = name_lower.str.contains(
            r'expansion|exp\.|promo|booster|edition|pack', regex=True
        ).astype(int)

    # Признаки из списков
    for col in ['Mechanics', 'Domains']:
        if col in df.columns:
            df[f'{col}_count'] = df[col].apply(len)

    return df


train = basic_features(train)
test = basic_features(test)


# 5
for col in ['Mechanics', 'Domains']:
    if col in train.columns:
        mlb = MultiLabelBinarizer()
        mlb.fit(pd.concat([train[col], test[col]], ignore_index=True))

        tr_enc = pd.DataFrame(mlb.transform(train[col]),
                              columns=[f'{col}_:{c}' for c in mlb.classes_],
                              index=train.index)
        te_enc = pd.DataFrame(mlb.transform(test[col]),
                              columns=[f'{col}_:{c}' for c in mlb.classes_],
                              index=test.index)
        train = pd.concat([train, tr_enc], axis=1)
        test = pd.concat([test, te_enc], axis=1)


# 6
y = train[TARGET].values

drop_cols = ['ID', TARGET, 'Name', 'Mechanics', 'Domains', 'BGG Rank']
feature_cols = [c for c in train.columns if c not in drop_cols and c in test.columns]

X = train[feature_cols].astype(float)
X_test = test[feature_cols].astype(float)

print('Число признаков:', X.shape[1])


#7

kf = KFold(n_splits=5, shuffle=True, random_state=42)
oof = np.zeros(len(X))
pred_test = np.zeros(len(X_test))

for fold, (tr_idx, va_idx) in enumerate(kf.split(X)):
    model = DecisionTreeRegressor(
        max_depth=8,
        min_samples_leaf=30,
        random_state=42,
    )
    model.fit(X.iloc[tr_idx], y[tr_idx])

    oof[va_idx] = model.predict(X.iloc[va_idx])
    pred_test += model.predict(X_test) / 5

    fold_rmse = np.sqrt(mean_squared_error(y[va_idx], oof[va_idx]))
    print(f'Fold {fold + 1}: RMSE = {fold_rmse:.5f}')

# 8
cv_rmse = np.sqrt(mean_squared_error(y, oof))
cv_mse  = mean_squared_error(y, oof)
print(f'\nCV RMSE: {cv_rmse:.5f}')
print(f'CV MSE : {cv_mse:.5f}')


pred_test = np.asarray(pred_test, dtype=float)
global_mean = float(np.mean(y))
pred_test = np.nan_to_num(pred_test, nan=global_mean, posinf=global_mean, neginf=global_mean)
pred_test = np.clip(pred_test, 1.0, 10.0)

submission = pd.DataFrame({
    'ID': range(len(pred_test)),
    'Rating Average': pred_test
})

submission.to_csv(os.path.join(BASE_DIR, 'submission.csv'), index=False)
print('\nСохранено submission.csv')