# Pulls in images from different sources
# Thomas Lloyd

import os
import sys
import urllib.request
from pathlib import Path

import flickrapi

keyword1 = 'toulouse'


def load_credentials():
    """Read the Flickr key and secret from the environment or a local .env file.

    The .env file sits next to this script and is ignored by git, so the
    credentials never enter the repository. See .env.example for the format.
    """
    env_file = Path(__file__).resolve().parent / '.env'
    if env_file.exists():
        for line in env_file.read_text().splitlines():
            line = line.strip()
            if not line or line.startswith('#') or '=' not in line:
                continue
            name, value = line.split('=', 1)
            os.environ.setdefault(name.strip(), value.strip().strip('"\''))

    api_key = os.environ.get('FLICKR_API_KEY')
    api_secret = os.environ.get('FLICKR_API_SECRET')
    if not api_key or not api_secret:
        sys.exit('Flickr credentials not found. Copy .env.example to .env and '
                 'fill in FLICKR_API_KEY and FLICKR_API_SECRET.')
    return api_key, api_secret


def initialize(api_key, api_secret):
    flickr = flickrapi.FlickrAPI(api_key, api_secret)
    return flickr


def pullimages(flickr):
    # photos = flickr.photos.search(user_id='60027860@N06', per_page='10')
    photos = flickr.walk(text=keyword1,
                         tag_mode='all',
                         tags=keyword1,
                         extras='url_c',
                         per_page=500,
                         sort='relevance')
    urls = []
    for i, photo in enumerate(photos):
        url = photo.get('url_c')
        urls.append(url)
        # get 50 urls
        if i > 5000:
            break
    return urls


def fakeurls():
    urls = []
    urls.append('https://live.staticflickr.com/7858/47443394111_c9b79def1b_c.jpg')
    urls.append('https://live.staticflickr.com/4181/34268611090_aa1b6cd86f_c.jpg')
    urls.append('https://live.staticflickr.com/4226/33953994894_7213c010f4_c.jpg')
    urls.append('https://live.staticflickr.com/4902/44209156090_48c2861574_c.jpg')
    urls.append('https://live.staticflickr.com/7328/27511837520_12d32ef9bb_c.jpg')

    for n in range(0, len(urls)):
        url = urls[n]
        if type(url) == str:
            print("url" + str(n) + ": " + url)
    return urls


def saveimages(urls, keyword1):
    print('beginning url download')
    for n in range(0, len(urls)):
        url = urls[n]
        if type(url) == str:
            # urllib.request.urlretrieve(url, '/mnt/f/amsterdam/ams' + str(n) + '.jpg')
            # urllib.request.urlretrieve(url, '/mnt/f/newyork/ny' + str(n) + '.jpg') # zero indexed
            # urllib.request.urlretrieve(url, '/Dropbox/Documents//tko' + str(n) + '.jpg') # zero indexed
            urllib.request.urlretrieve(url, '/Volumes/2018_SSD_TL/GlobalColorImages/' + keyword1 + '_flickr/' + keyword1 + '_flickr_' + str(n) + '.jpg')
            # urllib.request.urlretrieve(url, '/Users/thomaslloyd/Desktop/colorFinderMultiImages/' + str(n) + '.jpg')
        # else raise Exception('url type is not a string')


# main
if __name__ == '__main__':
    api_key, api_secret = load_credentials()
    flickr = initialize(api_key, api_secret)
    # urls = fakeurls()
    urls = pullimages(flickr)
    saveimages(urls, keyword1)
    print('number of urls stored: ' + str(len(urls)))
    print(keyword1 + ' images downloaded.')
