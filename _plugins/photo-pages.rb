# Builds the Photos section from _data/photos.json (synced from Adobe Portfolio
# by bin/sync_photos.py) and the site-only tweaks in _data/photo_overrides.yml.
#
# Leaves for the templates:
#   site.data.photo_years  - [{year, series: [...], photo_count}], newest year first
#   site.data.photo_stats  - {series_count, photo_count, first_year, last_year}
# and adds one page per series at /photos/<slug>/ with layout photo-series.
module PhotoPages
  class Generator < Jekyll::Generator
    safe true
    priority :high

    def generate(site)
      source = site.data['photos']
      return unless source && source['series']

      overrides = site.data['photo_overrides'] || {}
      known = source['series'].map { |s| s['slug'] }
      (overrides.keys - known).each do |slug|
        Jekyll.logger.warn 'Photos:', "photo_overrides.yml names '#{slug}', which is not a series on Adobe Portfolio"
      end

      series = source['series'].filter_map do |s|
        o = overrides[s['slug']] || {}
        next if o['hidden']

        build_series(s, o)
      end

      # Newest year first; within a year, keep the order set on Adobe Portfolio.
      years = series.group_by { |s| s['year'] }.sort_by { |year, _| -year.to_i }.map do |year, list|
        { 'year' => year, 'series' => list, 'photo_count' => list.sum { |s| s['count'] } }
      end
      ordered = years.flat_map { |y| y['series'] }
      ordered.each_with_index do |s, i|
        s['previous'] = i.positive? ? link(ordered[i - 1]) : nil
        s['next'] = i < ordered.size - 1 ? link(ordered[i + 1]) : nil
      end

      site.data['photo_years'] = years
      site.data['photo_stats'] = {
        'series_count' => ordered.size,
        'photo_count' => ordered.sum { |s| s['count'] },
        'first_year' => years.last && years.last['year'],
        'last_year' => years.first && years.first['year'],
      }
      ordered.each { |s| site.pages << SeriesPage.new(site, s) }
    end

    private

    def build_series(s, o)
      photos = s['photos'].map { |p| photo(p) }
      title = o['title'] || s['title']
      {
        'slug' => s['slug'],
        'title' => title,
        'year' => s['year'].to_s,
        'description' => o['description'] || s['description'],
        'url' => "/photos/#{s['slug']}/",
        'count' => photos.size,
        'cover' => cover(s, o, photos, title),
        'photos' => photos,
      }
    end

    # Adobe's own cover crop, unless photo_overrides.yml picks a photo by number.
    def cover(s, o, photos, title)
      number = o['cover']
      if number
        index = number.to_i - 1
        if index >= 0 && index < photos.size
          p = photos[index]
          return { 'src' => p['src'], 'srcset' => p['srcset'], 'position' => o['cover_position'] || '50% 50%' }
        end
        Jekyll.logger.warn 'Photos:', "#{title}: cover #{number} is out of range (1-#{photos.size}); using Adobe's cover"
      end
      files = s['cover'] || {}
      return photos.first.merge('position' => o['cover_position'] || '50% 50%') if files.empty?

      { 'src' => pick(files, 1280), 'srcset' => srcset(files), 'position' => o['cover_position'] || '50% 50%' }
    end

    def photo(p)
      files = p['files']
      { 'w' => p['w'], 'h' => p['h'], 'src' => pick(files, 1200), 'full' => pick(files, 99_999), 'srcset' => srcset(files) }
    end

    # The largest file no wider than `width`, else the smallest one.
    def pick(files, width)
      sizes = files.keys.map(&:to_i).sort
      files[(sizes.select { |w| w <= width }.last || sizes.first).to_s]
    end

    def srcset(files)
      files.sort_by { |w, _| w.to_i }.map { |w, url| "#{url} #{w}w" }.join(', ')
    end

    def link(s)
      { 'title' => s['title'], 'url' => s['url'] }
    end
  end

  class SeriesPage < Jekyll::PageWithoutAFile
    def initialize(site, series)
      super(site, site.source, "photos/#{series['slug']}", 'index.html')
      data.merge!(
        'layout' => 'photo-series',
        'title' => series['title'],
        'permalink' => series['url'],
        'description' => "#{series['title']}: #{series['count']} photographs, #{series['year']}.",
        'series' => series
      )
    end
  end
end
