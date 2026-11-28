"""Pure-function tests extracted from app AST to avoid UI and network startup."""
import ast
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd
import pytest

NAMES={'normalize_fips','clean_nyt_weekly','available_outcomes','feature_group','feature_weights','distance_components','rank_peers','dtw_distance','overlap','robustness_trials','summarize_scenarios','_safe_percap','make_raw_weekly_features','_window_frames','_current_window','clamp_to_nyt','nyt_coverage'}
ns={'START_SUNDAY':pd.Timestamp('2020-01-26'),'np':np,'pd':pd,'st':SimpleNamespace(session_state={}, caption=lambda *_: None)}
tree=ast.parse(Path(__file__).with_name('recoviz_v2.py').read_text())
exec(compile(ast.Module(body=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in NAMES],type_ignores=[]),'methods','exec'),ns)
X=pd.DataFrame({'nyt_cases_1':[0.,1.,3.],'nyt_cases_2':[0.,1.,3.],'nyt_deaths_1':[1.,2.,1.]},index=['a','b','c'])
W={'Cases':50,'Deaths':50}
def test_group_weights():
    assert np.allclose(ns['feature_weights'](X,W),[.25,.25,.5])
def test_zero_weights():
    with pytest.raises(ValueError): ns['feature_weights'](X,{})
@pytest.mark.parametrize('metric',['Euclidean','Manhattan','Cosine'])
def test_contributions(metric):
    d,p=ns['distance_components'](X,'a',ns['feature_weights'](X,W),metric)
    assert np.allclose(d**2 if metric=='Euclidean' else d,p.sum(axis=1))
    assert d['a']==pytest.approx(0)
@pytest.mark.parametrize('metric',['Euclidean','Manhattan','Cosine'])
def test_exclude_focus(metric):
    result=ns['rank_peers'](X,'a',10,W,metric)
    assert len(result)==2 and all(f!='a' for f,d in result)
    assert result[0][1]<=result[1][1]
def test_dtw():
    assert ns['dtw_distance']([1,2,3],[1,2,3],1)==0
    assert ns['dtw_distance']([1,2],[2,4],0)==pytest.approx(np.sqrt(5))
    assert ns['dtw_distance']([1,2,3],[1,1,2,3],1)==0
    assert np.isinf(ns['dtw_distance']([1,np.nan],[1,2],1))
def test_overlap():
    assert ns['overlap'](['a','b'],['b','c'])==pytest.approx(1/3)
def test_robustness_seed():
    a,b=ns['robustness_trials'](X,'a',1,W,'Euclidean',10)
    c,d=ns['robustness_trials'](X,'a',1,W,'Euclidean',10)
    pd.testing.assert_frame_equal(a,c); pd.testing.assert_frame_equal(b,d)
    assert b.retention_frequency.between(0,1).all()
def test_population():
    df=pd.DataFrame({'FIPS':['a','b'],'cases':[5,10],'deaths':[1,2]})
    pop=pd.DataFrame({'FIPS':['a','b'],'population':[1000,0]})
    out=ns['_safe_percap'](df,pop)
    assert out.cases.iloc[0]==500 and np.isnan(out.cases.iloc[1])
def test_coverage_and_imputation():
    weeks=pd.date_range('2021-01-03',periods=3,freq='W-SUN')
    nyt=pd.DataFrame([(f,w,i+j+1,i+j+1) for j,f in enumerate(['a','b','c']) for i,w in enumerate(weeks) if f!='c' or i==0],columns=['FIPS','week_end','cases','deaths'])
    ili=pd.DataFrame({'FIPS':['c'],'week_end':[weeks[0]],'ili_rate':[2.]})
    chr_df=pd.DataFrame({'FIPS':['a','b','c'],'population':[1000]*3,'smoking_rate':[1,2,3],'obesity_rate':[1,2,3],'diabetes_rate':[1,2,3]})
    ns['st'].session_state={'coverage':.6,'percap':False,'trust_optional':True}
    _,_,x,idx=ns['_window_frames'](nyt,ili,chr_df,weeks)
    assert list(x.index)==['a','b'] and list(idx.FIPS)==['a','b']
    assert np.isfinite(x.values).all()
def test_window_sunday():
    ns['st'].session_state={'focus_weeks':8,'align_date':'2021-03-10'}
    nyt=pd.DataFrame({'week_end':pd.date_range('2021-01-03',periods=16,freq='W-SUN')})
    start,end,weeks=ns['_current_window'](nyt,None)
    assert len(weeks)==8 and end==pd.Timestamp('2021-03-07')

@pytest.mark.parametrize('missing_column',[True,False])
def test_cases_only(missing_column):
    weeks=pd.date_range('2021-01-03',periods=3,freq='W-SUN')
    nyt=pd.DataFrame([(f,w,i+j+1) for j,f in enumerate(['a','b','c']) for i,w in enumerate(weeks)],columns=['FIPS','week_end','cases'])
    if not missing_column: nyt['deaths']=np.nan
    ili=pd.DataFrame({'FIPS':[], 'week_end':pd.Series(dtype='datetime64[ns]'),'ili_rate':[]})
    ns['st'].session_state={'coverage':.6,'percap':False,'trust_optional':False}
    out,_,x,idx=ns['_window_frames'](nyt,ili,pd.DataFrame(),weeks)
    assert out.deaths.isna().all()
    assert len(x)==3 and all(c.startswith('nyt_cases_') for c in x.columns)
    assert np.isclose(ns['feature_weights'](x,{'Cases':50,'Deaths':50}).sum(),1)
    assert len(ns['rank_peers'](x,'a',2,{'Cases':50,'Deaths':50}))==2


def test_fips_normalization():
    out=ns['normalize_fips'](pd.Series([' 1001.0 ', '01003', 'bad', None]))
    assert out.iloc[:2].tolist()==['01001','01003'] and out.iloc[2:].isna().all()

def test_weekly_cleanup():
    df=pd.DataFrame({'FIPS':['1001.0','01003','bad'],'week_end':['2021-01-02','01/03/2021','invalid'],'cases':['2','3','4']})
    out=ns['clean_nyt_weekly'](df)
    assert out.FIPS.tolist()==['01001','01003']
    assert (out.week_end==pd.Timestamp('2021-01-03')).all() and out.deaths.isna().all()

def test_empty_coverage():
    with pytest.raises(ValueError,match='No valid NYT'):
        ns['nyt_coverage'](pd.DataFrame({'week_end':[pd.NaT]}))

@pytest.mark.parametrize('axis,value',[('group','contribution'),('FIPS','DTW distance')])
def test_series_display_conversion(axis,value):
    series=pd.Series([0.5],index=['01001'])
    out=series.rename_axis(axis).reset_index(name=value)
    assert out.columns.tolist()==[axis,value]
    assert out.iloc[0].tolist()==['01001',0.5]

def test_no_invalid_series_reset_index_calls():
    source=Path(__file__).with_name('recoviz_v2.py').read_text()
    assert 'reset_index(names=' not in source

def test_peer_map_svg():
    import plotly.graph_objects as go
    from typing import List, Tuple, Optional
    namespace=locals() | {'np':np,'pd':pd}
    fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='plot_choropleth')
    exec(compile(ast.Module(body=[fn],type_ignores=[]),'map_svg','exec'),namespace)
    gaz=pd.DataFrame({'GEOID':['48113','48201','04013'],'lat':[32.8,29.8,33.5],'lon':[-96.8,-95.4,-112.1],'NAME':['Dallas','Harris','Maricopa'],'USPS':['TX','TX','AZ']})
    fig=namespace['plot_choropleth']([('48201',.1),('04013',.2)],gaz,'Test','48113')
    assert len(fig.data)==4 and all(t.type=='scatter' for t in fig.data)
    assert len(fig.data[1].x)==2 and list(fig.data[1].marker.color)==[.1,.2]
    assert fig.data[2].marker.symbol=='diamond'
    assert fig.layout.legend.orientation=='h' and fig.layout.legend.y < 0
    assert fig.layout.yaxis.scaleanchor is None and fig.layout.title.text is None
    assert fig.layout.xaxis.range[0] <= -126 and fig.layout.xaxis.range[1] >= -65
    assert fig.layout.yaxis.range[0] < min(gaz.lat) and fig.layout.yaxis.range[1] > max(gaz.lat)
    assert 'text' in fig.data[2].mode
    assert fig.layout.xaxis.range[0]<min(fig.data[1].x)<max(fig.data[1].x)<fig.layout.xaxis.range[1]
    assert 'Plotly.newPlot' in fig.to_html()

# Presentation regression tests: use a small Streamlit stub so no browser is needed.
TABLE_SCHEMAS = {
    'overview_peers': 'FIPS NAME USPS distance',
    'peer_rankings': 'FIPS NAME USPS distance',
    'feature_explanation': 'feature focus_z peer_z contribution',
    'temporal_peers': ['FIPS', 'DTW distance', 'NAME', 'USPS'],
    'peer_retention': 'FIPS NAME USPS retained_trials total_trials retention_frequency',
    'robustness_trials': 'trial scenario metric perturbation_pct Jaccard retention rank_agreement peer_ids Cases Deaths',
    'table1_dataset': 'focus start end counties features outcomes observed_rows per_100k coverage weights k optional_data_acknowledged',
    'table2_metrics': 'metric Jaccard_vs_Euclidean seconds',
    'table3_clusters': 'method clusters noise_fraction seconds silhouette davies_bouldin calinski_harabasz',
    'table4_projection': 'method trustworthiness seconds',
}

@pytest.mark.parametrize('table_id, columns', TABLE_SCHEMAS.items())
def test_guided_table_preserves_data(table_id, columns):
    from contextlib import nullcontext
    columns = columns.split() if isinstance(columns, str) else columns
    values = {col: [0.123456] for col in columns}
    for col in set(columns) & {'FIPS','focus'}: values[col]=['01001']
    if 'feature' in values: values['feature']=['nyt_deaths_2022-01-09']
    for col in set(columns) & {'per_100k','optional_data_acknowledged'}: values[col]=[True]
    original=pd.DataFrame(values); before=original.copy(deep=True)
    calls=[]
    def config(label, **kwargs): return {'label':label,**kwargs}
    fake=SimpleNamespace(markdown=lambda *_:None,caption=lambda *_:None,
        expander=lambda *a,**k:nullcontext(),
        column_config=SimpleNamespace(NumberColumn=config,TextColumn=config,CheckboxColumn=config),
        dataframe=lambda frame,**kwargs:calls.append((frame,kwargs)))
    nodes=[]
    for node in tree.body:
        if isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id in {'TABLE_COLUMNS','TABLE_GUIDES'} for t in node.targets): nodes.append(node)
        if isinstance(node,ast.FunctionDef) and node.name in {'readable_feature','guided_table'}: nodes.append(node)
    scope={'pd':pd,'st':fake}
    exec(compile(ast.Module(body=nodes,type_ignores=[]),'table_ui','exec'),scope)
    scope['guided_table'](original,table_id)
    pd.testing.assert_frame_equal(original,before)
    frame,opts=calls[0]
    assert opts['hide_index'] and set(opts['column_config'])==set(frame.columns)
    assert all(c['help'] and c['label'] for c in opts['column_config'].values())
    if 'Rank' in frame: assert frame.Rank.tolist()==[1]
    if 'feature' in frame: assert frame.feature.iloc[0]=='COVID-19 deaths (week ending Jan 09, 2022)'


def test_all_dataframe_displays_use_guided_table():
    direct=[]
    for fn in (n for n in tree.body if isinstance(n,ast.FunctionDef)):
        for n in ast.walk(fn):
            if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and isinstance(n.func.value,ast.Name) and n.func.value.id=='st' and n.func.attr in {'dataframe','table','data_editor'}:
                direct.append(fn.name)
    assert direct==['guided_table']


def test_rank_and_membership_distinct():
    a,b=ns['summarize_scenarios'](['a','b'],[({},['b','a']),({},['a','c'])])
    assert a.Jaccard.tolist()==pytest.approx([1,1/3])
    assert a.rank_agreement.tolist()==[0,.5]
    assert b.retained_trials.tolist()==[2,1]
    assert b.total_trials.tolist()==[2,2]

def test_custom_perturbation():
    a,b=ns['robustness_trials'](X,'a',1,W,'Euclidean',20,perturbation=.75)
    assert a.Cases.between(12.5,87.5).all()
    assert a.Deaths.between(12.5,87.5).all()
    assert (a.perturbation_pct==75).all()

def test_invalid_perturbation():
    with pytest.raises(ValueError): ns['robustness_trials'](X,'a',1,W,'Euclidean',10,perturbation=1)


def test_actual_packaged_dallas_and_time_windows():
    root=Path(__file__).parent/'data'
    nyt=pd.read_csv(root/'nyt_weekly.csv.gz',dtype={'FIPS':str},parse_dates=['week_end'])
    gaz=pd.read_csv(root/'2023_Gaz_counties_national.txt',sep='\t',dtype={'GEOID':str})
    nyt=nyt[nyt.FIPS.isin(gaz.GEOID)]
    chr_df=pd.read_csv(root/'chr_min.csv',dtype={'FIPS':str})
    ili=pd.DataFrame({'FIPS':pd.Series(dtype=str),'week_end':pd.Series(dtype='datetime64[ns]'),'ili_rate':pd.Series(dtype=float)})
    ns['st'].session_state={'coverage':.6,'percap':False,'trust_optional':False}
    weeks=pd.date_range(end=nyt.week_end.max(),periods=26,freq='W-SUN')
    _,_,matrix,_=ns['_window_frames'](nyt,ili,chr_df,weeks)
    weights=dict.fromkeys(['Cases','Deaths','ILI','Health'],50)
    trials,peers=ns['robustness_trials'](matrix,'48113',10,weights,'Euclidean',50)
    assert matrix.shape==(3124,52)
    assert trials.Jaccard.mean()==pytest.approx(.9418181818181819)
    assert trials.rank_agreement.mean()==pytest.approx(.702)
    assert peers.retained_trials.tolist()==[50,50,50,50,50,50,50,37,50,47]
    ns['_load_all']=lambda:(gaz,chr_df,ili,nyt)
    fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='time_sensitivity_matrices')
    exec(compile(ast.Module(body=[fn],type_ignores=[]),'time','exec'),ns)
    windows=ns['time_sensitivity_matrices'](matrix,'48113',weeks,[4,8,12])
    assert all(w[1].index.equals(windows[0][1].index) for w in windows)
    baseline=[f for f,d in ns['rank_peers'](windows[0][1],'48113',10,weights)]
    assert [ns['overlap'](baseline,[f for f,d in ns['rank_peers'](x,'48113',10,weights)]) for _,x,_ in windows[1:]]==pytest.approx([2/3,7/13,7/13])
    assert [ns['overlap'](baseline,[f for f,d in ns['rank_peers'](windows[0][1],'48113',10,weights,metric)]) for metric in ['Manhattan','Cosine']]==pytest.approx([9/11,.25])


def test_temporal_outcome_labels():
    node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='temporal_outcome_label')
    scope={}
    exec(compile(ast.Module(body=[node],type_ignores=[]),'labels','exec'),scope)
    label=scope['temporal_outcome_label']
    assert label('cases')=='COVID-19 Cases'
    assert label('deaths')=='COVID-19 Deaths'

def test_temporal_controls_have_help():
    node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='page_temporal')
    controls=[n for n in ast.walk(node) if isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id=='option_with_info']
    assert len(controls)==4
    assert all(len(n.args)==3 and isinstance(n.args[2],ast.Constant) and len(n.args[2].value)>50 for n in controls)
    outcome=next(n for n in controls if n.args[0].value=='Select Health Outcome')
    assert any(k.arg=='options' and isinstance(k.value,ast.Call) and k.value.func.id=='available_outcomes' for k in outcome.keywords)
    assert any(k.arg=='format_func' and k.value.id=='temporal_outcome_label' for k in outcome.keywords)
