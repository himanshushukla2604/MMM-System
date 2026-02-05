import React, { useState, useEffect } from 'react';
import { BarChart, Bar, LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip, Legend, ResponsiveContainer, PieChart, Pie, Cell } from 'recharts';
import { Upload, Play, TrendingUp, DollarSign, Target, AlertCircle, CheckCircle, Activity } from 'lucide-react';

const API_BASE = 'http://localhost:8000';

const COLORS = ['#3b82f6', '#10b981', '#f59e0b', '#ef4444', '#8b5cf6', '#ec4899'];

const MMMDashboard = () => {
  const [companies, setCompanies] = useState([]);
  const [selectedCompany, setSelectedCompany] = useState(null);
  const [channels, setChannels] = useState([]);
  const [mmmResults, setMmmResults] = useState(null);
  const [analytics, setAnalytics] = useState(null);
  const [loading, setLoading] = useState(false);
  const [activeTab, setActiveTab] = useState('upload');

  // Fetch companies on mount
  useEffect(() => {
    fetchCompanies();
    fetchChannels();
  }, []);

  // Fetch company data when selected
  useEffect(() => {
    if (selectedCompany) {
      fetchMMMResults(selectedCompany.id);
      fetchAnalytics(selectedCompany.id);
    }
  }, [selectedCompany]);

  const fetchCompanies = async () => {
    try {
      const response = await fetch(`${API_BASE}/api/companies`);
      const data = await response.json();
      setCompanies(data.companies || []);
    } catch (error) {
      console.error('Error fetching companies:', error);
    }
  };

  const fetchChannels = async () => {
    try {
      const response = await fetch(`${API_BASE}/api/channels`);
      const data = await response.json();
      setChannels(data.channels || []);
    } catch (error) {
      console.error('Error fetching channels:', error);
    }
  };

  const fetchMMMResults = async (companyId) => {
    try {
      const response = await fetch(`${API_BASE}/api/mmm/results/${companyId}`);
      if (response.ok) {
        const data = await response.json();
        setMmmResults(data.model);
      } else {
        setMmmResults(null);
      }
    } catch (error) {
      console.error('Error fetching MMM results:', error);
    }
  };

  const fetchAnalytics = async (companyId) => {
    try {
      const response = await fetch(`${API_BASE}/api/analytics/summary/${companyId}`);
      const data = await response.json();
      setAnalytics(data.summary);
    } catch (error) {
      console.error('Error fetching analytics:', error);
    }
  };

  const createCompany = async (name, industry) => {
    try {
      const response = await fetch(`${API_BASE}/api/companies`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ name, industry })
      });
      const data = await response.json();
      if (data.success) {
        fetchCompanies();
        return data.company;
      }
    } catch (error) {
      console.error('Error creating company:', error);
    }
  };

  const runMMM = async () => {
    if (!selectedCompany) return;
    
    setLoading(true);
    try {
      const response = await fetch(`${API_BASE}/api/mmm/run`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          company_id: selectedCompany.id,
          objective: 'maximize_roi'
        })
      });
      const data = await response.json();
      if (data.success) {
        setMmmResults(data.result);
        fetchMMMResults(selectedCompany.id);
      }
    } catch (error) {
      console.error('Error running MMM:', error);
    } finally {
      setLoading(false);
    }
  };

  const handleFileUpload = async (file) => {
    if (!selectedCompany) {
      alert('Please select a company first');
      return;
    }

    const formData = new FormData();
    formData.append('file', file);
    formData.append('campaign_id', '1'); // You'd need to select campaign

    setLoading(true);
    try {
      const response = await fetch(`${API_BASE}/api/upload/csv?campaign_id=1`, {
        method: 'POST',
        body: formData
      });
      const data = await response.json();
      if (data.success) {
        alert(`Successfully uploaded ${data.rows} rows`);
        fetchAnalytics(selectedCompany.id);
      }
    } catch (error) {
      console.error('Error uploading file:', error);
      alert('Error uploading file');
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="min-h-screen bg-gradient-to-br from-slate-900 via-blue-900 to-slate-900 text-white">
      {/* Header */}
      <div className="bg-slate-800/50 backdrop-blur border-b border-slate-700">
        <div className="max-w-7xl mx-auto px-6 py-4">
          <div className="flex items-center justify-between">
            <div className="flex items-center gap-3">
              <Activity className="w-8 h-8 text-blue-400" />
              <h1 className="text-2xl font-bold">MMM Analytics Platform</h1>
            </div>
            <div className="flex items-center gap-4">
              <select
                className="bg-slate-700 border border-slate-600 rounded-lg px-4 py-2"
                value={selectedCompany?.id || ''}
                onChange={(e) => {
                  const company = companies.find(c => c.id === parseInt(e.target.value));
                  setSelectedCompany(company);
                }}
              >
                <option value="">Select Company</option>
                {companies.map(company => (
                  <option key={company.id} value={company.id}>
                    {company.name}
                  </option>
                ))}
              </select>
              <button
                onClick={() => {
                  const name = prompt('Company name:');
                  const industry = prompt('Industry:');
                  if (name) createCompany(name, industry);
                }}
                className="bg-blue-600 hover:bg-blue-700 px-4 py-2 rounded-lg font-semibold"
              >
                + New Company
              </button>
            </div>
          </div>
        </div>
      </div>

      <div className="max-w-7xl mx-auto px-6 py-8">
        {/* Tabs */}
        <div className="flex gap-4 mb-8">
          {['upload', 'analytics', 'mmm', 'insights'].map((tab) => (
            <button
              key={tab}
              onClick={() => setActiveTab(tab)}
              className={`px-6 py-3 rounded-lg font-semibold transition-all ${
                activeTab === tab
                  ? 'bg-blue-600 shadow-lg'
                  : 'bg-slate-800 hover:bg-slate-700'
              }`}
            >
              {tab.charAt(0).toUpperCase() + tab.slice(1)}
            </button>
          ))}
        </div>

        {/* Upload Tab */}
        {activeTab === 'upload' && (
          <div className="grid md:grid-cols-2 gap-6">
            {/* File Upload */}
            <div className="bg-slate-800/50 backdrop-blur rounded-xl p-6 border border-slate-700">
              <div className="flex items-center gap-3 mb-4">
                <Upload className="w-6 h-6 text-blue-400" />
                <h2 className="text-xl font-bold">Upload Campaign Data</h2>
              </div>
              <div className="space-y-4">
                <div className="border-2 border-dashed border-slate-600 rounded-lg p-8 text-center">
                  <input
                    type="file"
                    accept=".csv"
                    onChange={(e) => {
                      if (e.target.files[0]) {
                        handleFileUpload(e.target.files[0]);
                      }
                    }}
                    className="hidden"
                    id="file-upload"
                  />
                  <label htmlFor="file-upload" className="cursor-pointer">
                    <Upload className="w-12 h-12 mx-auto mb-4 text-slate-400" />
                    <p className="text-lg font-semibold mb-2">Drop CSV file or click to upload</p>
                    <p className="text-sm text-slate-400">
                      Format: date, channel, spend, impressions, clicks, conversions
                    </p>
                  </label>
                </div>
                <div className="bg-slate-900/50 p-4 rounded-lg">
                  <p className="text-sm text-slate-400 mb-2">Required columns:</p>
                  <ul className="text-sm space-y-1">
                    <li>• date (YYYY-MM-DD)</li>
                    <li>• channel (must match available channels)</li>
                    <li>• spend (numeric)</li>
                    <li>• conversions/sales (numeric)</li>
                    <li>• impressions (optional, 0 if not tracked)</li>
                    <li>• clicks (optional, 0 if not tracked)</li>
                  </ul>
                </div>
              </div>
            </div>

            {/* Available Channels */}
            <div className="bg-slate-800/50 backdrop-blur rounded-xl p-6 border border-slate-700">
              <h2 className="text-xl font-bold mb-4">Available Channels</h2>
              <div className="space-y-2 max-h-96 overflow-y-auto">
                {channels.map((channel) => (
                  <div key={channel.id} className="bg-slate-900/50 p-3 rounded-lg flex justify-between items-center">
                    <div>
                      <p className="font-semibold">{channel.name}</p>
                      <p className="text-xs text-slate-400">{channel.type}</p>
                    </div>
                    <div className="text-xs space-y-1">
                      {channel.has_impressions && (
                        <span className="bg-green-600/20 text-green-400 px-2 py-1 rounded block text-center">
                          Impressions
                        </span>
                      )}
                      {channel.has_clicks && (
                        <span className="bg-blue-600/20 text-blue-400 px-2 py-1 rounded block text-center">
                          Clicks
                        </span>
                      )}
                    </div>
                  </div>
                ))}
              </div>
            </div>
          </div>
        )}

        {/* Analytics Tab */}
        {activeTab === 'analytics' && analytics && (
          <div className="space-y-6">
            {/* KPIs */}
            <div className="grid md:grid-cols-4 gap-6">
              <div className="bg-slate-800/50 backdrop-blur rounded-xl p-6 border border-slate-700">
                <div className="flex items-center gap-3 mb-2">
                  <DollarSign className="w-6 h-6 text-green-400" />
                  <p className="text-slate-400">Total Spend</p>
                </div>
                <p className="text-3xl font-bold">
                  ${analytics.total_spend.toLocaleString()}
                </p>
              </div>
              <div className="bg-slate-800/50 backdrop-blur rounded-xl p-6 border border-slate-700">
                <div className="flex items-center gap-3 mb-2">
                  <Target className="w-6 h-6 text-blue-400" />
                  <p className="text-slate-400">Conversions</p>
                </div>
                <p className="text-3xl font-bold">
                  {analytics.total_conversions.toLocaleString()}
                </p>
              </div>
              <div className="bg-slate-800/50 backdrop-blur rounded-xl p-6 border border-slate-700">
                <div className="flex items-center gap-3 mb-2">
                  <TrendingUp className="w-6 h-6 text-purple-400" />
                  <p className="text-slate-400">Overall ROI</p>
                </div>
                <p className="text-3xl font-bold">
                  {analytics.overall_roi.toFixed(2)}x
                </p>
              </div>
              <div className="bg-slate-800/50 backdrop-blur rounded-xl p-6 border border-slate-700">
                <div className="flex items-center gap-3 mb-2">
                  <Activity className="w-6 h-6 text-orange-400" />
                  <p className="text-slate-400">Data Points</p>
                </div>
                <p className="text-3xl font-bold">
                  {analytics.data_points}
                </p>
              </div>
            </div>

            {/* Channel Performance */}
            <div className="bg-slate-800/50 backdrop-blur rounded-xl p-6 border border-slate-700">
              <h2 className="text-xl font-bold mb-4">Channel Performance</h2>
              <ResponsiveContainer width="100%" height={300}>
                <BarChart data={analytics.channel_breakdown}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#334155" />
                  <XAxis dataKey="channel" stroke="#94a3b8" />
                  <YAxis stroke="#94a3b8" />
                  <Tooltip contentStyle={{ backgroundColor: '#1e293b', border: '1px solid #334155' }} />
                  <Legend />
                  <Bar dataKey="spend" fill="#3b82f6" name="Spend" />
                  <Bar dataKey="conversions" fill="#10b981" name="Conversions" />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>
        )}

        {/* MMM Tab */}
        {activeTab === 'mmm' && (
          <div className="space-y-6">
            {/* Run MMM Button */}
            <div className="bg-slate-800/50 backdrop-blur rounded-xl p-6 border border-slate-700">
              <div className="flex items-center justify-between">
                <div>
                  <h2 className="text-xl font-bold mb-2">Marketing Mix Model</h2>
                  <p className="text-slate-400">
                    AI-powered model selection using LangGraph
                  </p>
                </div>
                <button
                  onClick={runMMM}
                  disabled={loading || !selectedCompany}
                  className={`flex items-center gap-2 px-6 py-3 rounded-lg font-semibold ${
                    loading || !selectedCompany
                      ? 'bg-slate-700 cursor-not-allowed'
                      : 'bg-green-600 hover:bg-green-700'
                  }`}
                >
                  <Play className="w-5 h-5" />
                  {loading ? 'Running...' : 'Run MMM Analysis'}
                </button>
              </div>
            </div>

            {/* MMM Results */}
            {mmmResults && (
              <>
                {/* Model Info */}
                <div className="bg-slate-800/50 backdrop-blur rounded-xl p-6 border border-slate-700">
                  <h3 className="text-lg font-bold mb-4">Model Information</h3>
                  <div className="grid md:grid-cols-3 gap-4">
                    <div>
                      <p className="text-slate-400 text-sm mb-1">Model Selected</p>
                      <p className="text-xl font-bold">{mmmResults.model_name}</p>
                    </div>
                    <div>
                      <p className="text-slate-400 text-sm mb-1">R² Score</p>
                      <p className="text-xl font-bold">{mmmResults.performance.r2_score.toFixed(3)}</p>
                    </div>
                    <div>
                      <p className="text-slate-400 text-sm mb-1">RMSE</p>
                      <p className="text-xl font-bold">{mmmResults.performance.rmse.toFixed(2)}</p>
                    </div>
                  </div>
                  <div className="mt-4 p-4 bg-blue-500/10 border border-blue-500/30 rounded-lg">
                    <p className="text-sm"><strong>Selection Reason:</strong> {mmmResults.selection.reason}</p>
                  </div>
                </div>

                {/* Attribution */}
                <div className="grid md:grid-cols-2 gap-6">
                  {/* Attribution Pie Chart */}
                  <div className="bg-slate-800/50 backdrop-blur rounded-xl p-6 border border-slate-700">
                    <h3 className="text-lg font-bold mb-4">Channel Attribution</h3>
                    <ResponsiveContainer width="100%" height={300}>
                      <PieChart>
                        <Pie
                          data={Object.entries(mmmResults.attribution || {}).map(([channel, data]) => ({
                            name: channel,
                            value: data.contribution_pct
                          }))}
                          cx="50%"
                          cy="50%"
                          labelLine={false}
                          label={({name, value}) => `${name}: ${value.toFixed(1)}%`}
                          outerRadius={100}
                          fill="#8884d8"
                          dataKey="value"
                        >
                          {Object.keys(mmmResults.attribution || {}).map((_, index) => (
                            <Cell key={`cell-${index}`} fill={COLORS[index % COLORS.length]} />
                          ))}
                        </Pie>
                        <Tooltip contentStyle={{ backgroundColor: '#1e293b', border: '1px solid #334155' }} />
                      </PieChart>
                    </ResponsiveContainer>
                  </div>

                  {/* ROI Table */}
                  <div className="bg-slate-800/50 backdrop-blur rounded-xl p-6 border border-slate-700">
                    <h3 className="text-lg font-bold mb-4">Channel ROI</h3>
                    <div className="space-y-2">
                      {Object.entries(mmmResults.roi_metrics || {}).map(([channel, data]) => (
                        <div key={channel} className="bg-slate-900/50 p-3 rounded-lg">
                          <div className="flex justify-between items-center">
                            <span className="font-semibold">{channel}</span>
                            <span className={`text-lg font-bold ${
                              data.roi > 1 ? 'text-green-400' : 'text-red-400'
                            }`}>
                              {data.roi.toFixed(2)}x
                            </span>
                          </div>
                          <div className="flex justify-between text-sm text-slate-400 mt-1">
                            <span>Spend: ${data.total_spend.toFixed(0)}</span>
                            <span>Returns: ${data.estimated_conversions.toFixed(0)}</span>
                          </div>
                        </div>
                      ))}
                    </div>
                  </div>
                </div>
              </>
            )}

            {!mmmResults && !loading && (
              <div className="bg-slate-800/50 backdrop-blur rounded-xl p-12 border border-slate-700 text-center">
                <AlertCircle className="w-16 h-16 mx-auto mb-4 text-slate-400" />
                <p className="text-xl text-slate-400">
                  No MMM results yet. Upload data and run analysis.
                </p>
              </div>
            )}
          </div>
        )}

        {/* Insights Tab */}
        {activeTab === 'insights' && mmmResults && (
          <div className="space-y-6">
            <div className="bg-slate-800/50 backdrop-blur rounded-xl p-6 border border-slate-700">
              <h2 className="text-xl font-bold mb-4">AI-Generated Insights</h2>
              <div className="space-y-4">
                {Object.entries(mmmResults.roi_metrics || {})
                  .sort(([,a], [,b]) => b.roi - a.roi)
                  .map(([channel, data], idx) => {
                    const isTop = idx === 0;
                    const isBottom = idx === Object.keys(mmmResults.roi_metrics).length - 1;
                    
                    return (
                      <div key={channel} className={`p-4 rounded-lg border ${
                        isTop ? 'bg-green-500/10 border-green-500/30' :
                        isBottom ? 'bg-red-500/10 border-red-500/30' :
                        'bg-slate-900/50 border-slate-700'
                      }`}>
                        <div className="flex items-start gap-3">
                          {isTop && <CheckCircle className="w-5 h-5 text-green-400 flex-shrink-0 mt-1" />}
                          {isBottom && <AlertCircle className="w-5 h-5 text-red-400 flex-shrink-0 mt-1" />}
                          <div className="flex-1">
                            <p className="font-semibold mb-1">{channel}</p>
                            <p className="text-sm text-slate-400">
                              {isTop && `🎯 Top performer with ${data.roi.toFixed(2)}x ROI. Consider increasing budget allocation.`}
                              {isBottom && `⚠️ Underperforming with ${data.roi.toFixed(2)}x ROI. Consider reallocation or optimization.`}
                              {!isTop && !isBottom && `ROI: ${data.roi.toFixed(2)}x - Performing within expected range.`}
                            </p>
                          </div>
                        </div>
                      </div>
                    );
                  })}
              </div>
            </div>
          </div>
        )}
      </div>
    </div>
  );
};

export default MMMDashboard;