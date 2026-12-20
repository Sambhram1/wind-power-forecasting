function results = wind_sim(startDate, days, horizonHours, animate)
%WIND_SIM  Wind power forecasting simulation on real Kelmarsh turbine data.
%
%   wind_sim                              one week from 15 Nov 2021, 1 hour ahead
%   wind_sim([2021 3 1], 5, 6)            5 days from 1 Mar 2021, 6 hours ahead
%   r = wind_sim([2021 3 1], 5, 1, false) final frame only, no animation
%
% The model is trained here, in MATLAB: ridge regression on past power and wind,
% with and without db4 wavelet features. It trains on 2018-19, picks its penalty
% on 2020 and is scored on 2021. Needs no toolboxes. Also runs in GNU Octave.

if nargin < 1 || isempty(startDate),    startDate = [2021 11 15]; end
if nargin < 2 || isempty(days),         days = 7;                 end
if nargin < 3 || isempty(horizonHours), horizonHours = 1;         end
if nargin < 4 || isempty(animate),      animate = true;           end

RATED = 2050;                          % kW, Senvion MM92
h = round(horizonHours * 6);           % steps of 10 minutes
if h < 1, error('wind_sim:horizon', 'The horizon must be at least 10 minutes (1/6 hour).'); end

here = fileparts(mfilename('fullpath'));
d = load_data(fullfile(here, 'kelmarsh_turbine1.csv'));

fprintf('Training on 2018-19, %g h ahead...\n', horizonHours);
train = make_samples(d, [2018 2019], h, 3);
val   = make_samples(d, 2020, h, 6);
test  = make_samples(d, 2021, h, 6);

raw  = fit_ridge(train, val, train.rawColumns);
full = fit_ridge(train, val, 1:size(train.X, 2));

results.horizonHours = horizonHours;
results.testForecasts = numel(test.y);
results.persistenceNRMSE = nrmse(test.now, test.y, RATED);
results.rawNRMSE = nrmse(predict(raw, test.X, RATED), test.y, RATED);
results.waveletNRMSE = nrmse(predict(full, test.X, RATED), test.y, RATED);
fprintf('\n2021 test year, %d forecasts. NRMSE, %% of rated power:\n', results.testForecasts);
fprintf('  Persistence              %6.2f\n', results.persistenceNRMSE);
fprintf('  Ridge, raw features      %6.2f\n', results.rawNRMSE);
fprintf('  Ridge, raw + wavelet     %6.2f\n\n', results.waveletNRMSE);

% Samples for the simulated days, one every 10 minutes
live = make_samples(d, startDate(1), h, 1);
first = find(d.year == startDate(1) & d.month == startDate(2) & d.day == startDate(3), 1);
if isempty(first), error('wind_sim:date', 'That start date is not in the data (2018 to 2021).'); end
if startDate(1) ~= 2021
    warning('wind_sim:seen', 'Only 2021 was kept unseen. The model has used data from %d.', startDate(1));
end
in = find(live.origin >= first & live.origin < first + days * 144);
if isempty(in), error('wind_sim:gap', 'The turbine has no usable data for those days.'); end
forecast = predict(full, live.X(in, :), RATED);
results.figure = dashboard(d, live, in, forecast, first, days, h, RATED, animate);
end

% ------------------------------------------------------------------ data
function d = load_data(file)
fid = fopen(file);
if fid < 0, error('wind_sim:data', 'Cannot find %s. Keep it beside wind_sim.m.', file); end
c = textscan(fid, '%f %f %f %f %f %f %f', 'Delimiter', ',', 'HeaderLines', 1);
fclose(fid);
d = struct('year', c{1}, 'month', c{2}, 'day', c{3}, 'hour', c{4}, 'minute', c{5}, ...
           'power', c{6}, 'wind', c{7});
d.powerPast = fill_forward(d.power, 3);
d.windPast  = fill_forward(d.wind, 3);
end

function x = fill_forward(x, limit)
% Carry the last reading forward, never backward, so no future value is used.
for k = 1:limit
    gap = find(isnan(x(2:end)) & ~isnan(x(1:end-1))) + 1;
    x(gap) = x(gap - 1);
end
end

function s = make_samples(d, years, h, stride)
W = 256;                               % about 43 h of history
rows = find(ismember(d.year, years));
origin = (rows(1) + W - 1 : stride : rows(end) - h)';
idx = bsxfun(@plus, origin, -W + 1:0);
P = d.powerPast(idx);  V = d.windPast(idx);  y = d.power(origin + h);
ok = ~any(isnan(P), 2) & ~any(isnan(V), 2) & ~isnan(y);
P = P(ok, :);  V = V(ok, :);

lags = W - [0 1 2 3 4 5 8 11 17 23 35 71 143];
rawX = [P(:, lags), V(:, lags), V(:, W).^3];
for span = [6 18 36 144]
    recent = W - span + 1:W;
    rawX = [rawX, mean(P(:, recent), 2), mean(V(:, recent), 2), ...
            std(P(:, recent), 1, 2), std(V(:, recent), 1, 2)]; %#ok<AGROW>
end
waveX = [];
C = wavelet_operators(W);
for k = 1:numel(C)
    pick = C{k}([W, W - 3, W - 12], :)';           % newest value, 30 min and 2 h before
    for signal = {P, V}
        q = signal{1} * pick;
        waveX = [waveX, q(:, 1), q(:, 1) - q(:, 2), q(:, 1) - q(:, 3)]; %#ok<AGROW>
    end
end
s = struct('X', [rawX, waveX], 'y', y(ok), 'now', P(:, W), 'origin', origin(ok), ...
           'rawColumns', 1:size(rawX, 2));
end

% --------------------------------------------------------------- wavelets
function C = wavelet_operators(n)
% C{k} * x is the k-th db4 component of x: slow trend first, fastest detail last.
% The components add up to x. Building matrices once makes all windows fast.
persistent cache cachedN
if ~isempty(cache) && cachedN == n, C = cache; return, end
levels = 5;
lo = [-0.010597401785069032, 0.0328830116668852, 0.030841381835560764, -0.18703481171909309, ...
      -0.027983769416859854, 0.6308807679298589, 0.7148465705529157, 0.2303778133088965];
L = numel(lo);
hi = fliplr(lo) .* (-1).^(1:L);
approx = eye(n);  details = cell(1, levels);  sizes = zeros(1, levels);
for k = 1:levels
    sizes(k) = size(approx, 1);
    details{k} = analyse(approx, hi);
    approx = analyse(approx, lo);
end
C = cell(1, levels + 1);
C{1} = rebuild(approx, fliplr(lo), levels, sizes, fliplr(lo));
for k = levels:-1:1
    C{levels - k + 2} = rebuild(details{k}, fliplr(hi), k, sizes, fliplr(lo));
end
total = zeros(n);
for k = 1:numel(C), total = total + C{k}; end
assert(max(max(abs(total - eye(n)))) < 1e-8, 'Wavelet components do not add back to the signal.');
cache = C;  cachedN = n;
end

function out = analyse(x, f)
% Filter each column with mirrored edges, then keep every second sample.
L = numel(f);  n = size(x, 1);
padded = [x(L-1:-1:1, :); x; x(n:-1:n-L+2, :)];
y = conv2(padded, f(:), 'valid');
out = y(2:2:end, :);
end

function x = rebuild(x, f, level, sizes, lowpass)
for k = level:-1:1
    up = zeros(2 * size(x, 1) - 1, size(x, 2));
    up(1:2:end, :) = x;
    y = conv2(up, f(:));
    x = y(numel(f) - 1 + (0:sizes(k) - 1), :);
    f = lowpass;                        % after the first step, only low-pass
end
end

% ------------------------------------------------------------------ model
function m = fit_ridge(train, val, cols)
X = train.X(:, cols);
m.cols = cols;  m.mu = mean(X, 1);  m.sd = std(X, 0, 1);  m.sd(m.sd == 0) = 1;
m.offset = mean(train.y);
Z = bsxfun(@rdivide, bsxfun(@minus, X, m.mu), m.sd);
A = Z' * Z;  b = Z' * (train.y - m.offset);
best = inf;
for lambda = 10.^(-1:4)
    trial = m;
    trial.w = (A + lambda * eye(size(A))) \ b;
    e = mean((predict(trial, val.X, inf) - val.y).^2);
    if e < best, best = e;  chosen = trial; end
end
m = chosen;
end

function p = predict(m, X, rated)
Z = bsxfun(@rdivide, bsxfun(@minus, X(:, m.cols), m.mu), m.sd);
p = min(max(Z * m.w + m.offset, 0), rated);
end

function e = nrmse(p, y, rated)
e = 100 * sqrt(mean((p - y).^2)) / rated;
end

% -------------------------------------------------------------- dashboard
function fig = dashboard(d, live, in, forecast, first, days, h, RATED, animate)
blue = [0.145 0.49 0.878];  orange = [0.957 0.447 0.188];  grey = [0.63 0.63 0.63];  ink = [0.1 0.1 0.1];
W = 256;  C = wavelet_operators(W);
span = first:min(first + days * 144 + h, numel(d.power));
t = (span - first)' / 144;                         % days since the start
predicted = nan(size(t));  naive = predicted;
at = live.origin(in) + h - first + 1;
predicted(at) = forecast;  naive(at) = live.now(in);
actual = d.power(span);

fig = figure('Color', 'w', 'Name', 'Wind power forecasting simulation', ...
             'Units', 'pixels', 'Position', [60 60 1280 720]);
if exist('theme', 'file'), theme(fig, 'light'); end   % newer MATLAB may default to dark

% Forecast panel
ax = axes('Position', [0.36 0.60 0.61 0.32]); hold on; grid on
hActual = plot(t, nan(size(t)), 'Color', ink, 'LineWidth', 1.5);
hPred = plot(t, nan(size(t)), 'Color', blue, 'LineWidth', 2);
hNow = plot([0 0], [0 RATED], '--', 'Color', grey);
xlim([0 days]); ylim([0 RATED * 1.15]);
ylabel('Power (kW)'); xlabel(sprintf('Days since %d-%02d-%02d', d.year(first), d.month(first), d.day(first)));
legend([hActual hPred], {'Actual power', sprintf('Forecast made %g h earlier', h / 6)}, ...
       'Location', 'northwest', 'Orientation', 'horizontal');
title(ax, 'Forecast against reality');

% Turbine
axT = axes('Position', [0.03 0.46 0.25 0.46]); hold on; axis equal off
patch([-0.05 0.05 0.025 -0.025], [-1.75 -1.75 0 0], [0.85 0.85 0.87], 'EdgeColor', grey);
blades = zeros(1, 3);
for k = 1:3, blades(k) = double(patch(0, 0, [0.93 0.93 0.95], 'EdgeColor', ink)); end
plot(0, 0, 'o', 'MarkerSize', 9, 'MarkerFaceColor', ink, 'MarkerEdgeColor', ink);
xlim([-1.15 1.15]); ylim([-1.8 1.1]);
hTitle = title(axT, '');

% Power curve with the operating point
axes('Position', [0.06 0.09 0.22 0.29]); hold on; grid on
some = 1:40:numel(d.power);
plot(d.wind(some), d.power(some), '.', 'Color', [0.72 0.84 0.97], 'MarkerSize', 4);
hPoint = plot(nan, nan, 'o', 'MarkerSize', 10, 'MarkerFaceColor', orange, 'MarkerEdgeColor', ink);
xlim([0 20]); ylim([0 RATED * 1.05]); xlabel('Wind speed (m/s)'); ylabel('Power (kW)');
title('Power curve and current operating point');

% Wavelet components of the window the model sees now
names = {'Slow trend (over 11 h)', 'Medium (1.3 to 11 h)', 'Fast (under 1.3 h)'};
groups = {1, 2:4, 5:6};  hBand = zeros(1, 3);
hours = (-W + 1:0) / 6;
for k = 1:3
    axes('Position', [0.36 0.39 - 0.15 * (k - 1) 0.30 0.10]); hold on; grid on
    hBand(k) = double(plot(hours, nan(1, W), 'Color', blue, 'LineWidth', 1.3));
    xlim([hours(1) 0]); title(names{k}, 'FontSize', 9);
    if k < 3, set(gca, 'XTickLabel', {}); else, xlabel('Hours before now (kW on vertical axes)'); end
end

% Running score
axes('Position', [0.73 0.09 0.24 0.38]); hold on; grid on
hPersist = plot(t, nan(size(t)), 'Color', grey, 'LineWidth', 2);
hModel = plot(t, nan(size(t)), 'Color', blue, 'LineWidth', 2);
xlim([0 days]); xlabel('Days'); ylabel('NRMSE so far (% of rated)');
legend([hPersist hModel], {'Persistence', 'Ridge + wavelet'}, 'Location', 'northeast');
title('Running error (lower is better)');

seen = ~isnan(actual) & ~isnan(predicted);
count = cumsum(seen);  count(count == 0) = nan;
runModel = running(predicted - actual, seen, count, RATED);
runPersist = running(naive - actual, seen, count, RATED);
top = max([runModel(count > 12); runPersist(count > 12); 1]);
ylim([0 top * 1.35]);

last = days * 144;
if animate, frames = 1:2:last; else, frames = last; end
if frames(end) ~= last, frames(end + 1) = last; end
blade = [0.02 0.30 1.00 0.30 0.02; -0.02 -0.09 0 0.03 0.02];
angle = 0;
for n = frames
    if ~ishandle(fig), return, end                 % the user closed the window
    row = first + n - 1;
    v = d.windPast(row);  p = d.powerPast(row);
    set(hActual, 'YData', upto(actual, n));
    set(hPred, 'YData', upto(predicted, n + h));
    set(hNow, 'XData', [t(n) t(n)]);
    set(hPoint, 'XData', v, 'YData', p);
    set(hPersist, 'YData', upto(runPersist, n));
    set(hModel, 'YData', upto(runModel, n));
    if ~isnan(v), angle = angle - 0.05 * min(v, 12); end   % illustrative speed, not true rpm
    for k = 1:3
        a = angle + (k - 1) * 2 * pi / 3;
        xy = [cos(a) -sin(a); sin(a) cos(a)] * blade;
        set(blades(k), 'XData', xy(1, :), 'YData', xy(2, :));
    end
    window = d.powerPast(row - W + 1:row);
    for k = 1:3
        part = zeros(W, 1);
        for g = groups{k}, part = part + C{g} * window; end
        set(hBand(k), 'YData', part');
    end
    set(hTitle, 'String', sprintf('%d-%02d-%02d %02d:%02d   %.1f m/s   %.0f kW', d.year(row), ...
        d.month(row), d.day(row), d.hour(row), d.minute(row), v, p));
    drawnow;
    if animate, pause(0.02); end
end
end

function r = running(err, seen, count, rated)
err(~seen) = 0;
r = 100 * sqrt(cumsum(err.^2) ./ count) / rated;
end

function y = upto(y, n)
y(n + 1:end) = nan;
end
